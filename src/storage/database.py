# MỤC ĐÍCH TỔNG QUÁT: LƯU, ĐỌC VÀ THỐNG KÊ DỮ LIỆU NHẬN DIỆN BẰNG SQLITE.
"""
Lớp cơ sở dữ liệu cho ứng dụng nhận diện mũ bảo hiểm.
Quản lý SQLite, tự tạo bảng, lưu nhận diện kèm nguồn dữ liệu
và xuất bản ghi kiểm tra mà không phụ thuộc vào giao diện.
"""

import os
import sys
import sqlite3
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from typing import List, Dict, Any, Optional
import pandas as pd

# Đảm bảo thư mục gốc của dự án có trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATABASE_PATH, DATABASE_DIR


class DatabaseManager:
    """Encapsulates all SQLite operations for detections, violations, and history."""

    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_database(self):
        """Creates the database schema automatically if it does not exist."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    track_id INTEGER,
                    screenshot_path TEXT,
                    source_type TEXT NOT NULL,
                    bike_count INTEGER DEFAULT 0,
                    helmet_count INTEGER DEFAULT 0,
                    no_helmet_count INTEGER DEFAULT 0,
                    bbox_coords TEXT
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp ON detections(timestamp);
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_class ON detections(class_name);
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_track ON detections(track_id);
            """)

    def log_detection(
        self,
        class_name: str,
        confidence: float,
        source_type: str = "uploaded_video",
        track_id: Optional[int] = None,
        screenshot_path: Optional[str] = None,
        bike_count: int = 0,
        helmet_count: int = 0,
        no_helmet_count: int = 0,
        bbox_coords: Optional[str] = None,
        timestamp: Optional[str] = None
    ) -> int:
        """Stores a confirmed detection record."""
        ts = timestamp if timestamp else datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO detections (
                    timestamp, class_name, confidence, track_id,
                    screenshot_path, source_type, bike_count,
                    helmet_count, no_helmet_count, bbox_coords
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts, class_name, float(confidence), track_id,
                screenshot_path, source_type, int(bike_count),
                int(helmet_count), int(no_helmet_count), bbox_coords
            ))
            return cursor.lastrowid

    def log_violation(
        self,
        violation_type: str = "NoHelmet",
        confidence: float = 0.0,
        bike_count: int = 1,
        no_helmet_count: int = 1,
        screenshot_path: Optional[str] = None,
        source_type: str = "uploaded_video",
        track_id: Optional[int] = None,
        bbox_coords: Optional[str] = None
    ) -> int:
        """Convenience method to log infractions into the detections table."""
        return self.log_detection(
            class_name=violation_type,
            confidence=confidence,
            source_type=source_type,
            track_id=track_id,
            screenshot_path=screenshot_path,
            bike_count=bike_count,
            helmet_count=0,
            no_helmet_count=no_helmet_count,
            bbox_coords=bbox_coords
        )

    def get_recent_violations(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieves recent violations as a list of dicts."""
        df = self.get_detections_df(limit=limit)
        return df.to_dict(orient="records")

    def get_detections_df(
        self,
        class_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        search_query: Optional[str] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """Retrieves detections as a pandas DataFrame with optional filters."""
        query = "SELECT * FROM detections WHERE 1=1"
        params = []

        if class_filter and class_filter != "All":
            query += " AND class_name = ?"
            params.append(class_filter)

        if source_filter and source_filter != "All":
            query += " AND source_type = ?"
            params.append(source_filter)

        if search_query:
            query += " AND (timestamp LIKE ? OR screenshot_path LIKE ? OR class_name LIKE ?)"
            params.extend([f"%{search_query}%", f"%{search_query}%", f"%{search_query}%"])

        query += " ORDER BY id DESC"
        if limit:
            query += f" LIMIT {int(limit)}"

        with self._connection() as conn:
            df = pd.read_sql_query(query, conn, params=params)

        return df

    def export_to_csv(self, output_path: Path) -> str:
        """Exports the entire detections table to a CSV file."""
        df = self.get_detections_df()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        return str(output_path)


# Một đối tượng dùng chung duy nhất trong toàn ứng dụng
db = DatabaseManager()

