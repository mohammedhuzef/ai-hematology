import os
import json
import uuid
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime, timezone
from typing import Dict, Any, List

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DATABASE_NAME = "hematology_db"
COLLECTION_NAME = "scan_reports"

# Local persistent storage path when MongoDB is unavailable
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
LOCAL_REPORTS_FILE = os.path.join(DATA_DIR, "reports.json")


class Database:
    client: AsyncIOMotorClient = None
    db = None
    collection = None
    mongo_available: bool = False

    @classmethod
    def _ensure_local_storage(cls):
        """Ensures the local data directory and reports file exist."""
        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(LOCAL_REPORTS_FILE):
            try:
                with open(LOCAL_REPORTS_FILE, "w", encoding="utf-8") as f:
                    json.dump([], f)
            except Exception as e:
                print(f"Error creating local reports file: {e}")

    @classmethod
    def _read_local_reports(cls) -> List[Dict[str, Any]]:
        cls._ensure_local_storage()
        try:
            with open(LOCAL_REPORTS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error reading local reports: {e}")
            return []

    @classmethod
    def _write_local_reports(cls, reports: List[Dict[str, Any]]):
        cls._ensure_local_storage()
        try:
            with open(LOCAL_REPORTS_FILE, "w", encoding="utf-8") as f:
                json.dump(reports, f, indent=2, default=str)
        except Exception as e:
            print(f"Error saving local reports: {e}")

    @classmethod
    async def connect(cls):
        """Attempts to connect to MongoDB with a short timeout; falls back gracefully."""
        cls._ensure_local_storage()
        try:
            # Use short timeout (500ms) to avoid blocking startup if MongoDB is not running
            client = AsyncIOMotorClient(MONGO_URI, serverSelectionTimeoutMS=500)
            # Test connection
            await client.admin.command('ping')
            cls.client = client
            cls.db = cls.client[DATABASE_NAME]
            cls.collection = cls.db[COLLECTION_NAME]
            cls.mongo_available = True
            print(f"Connected to MongoDB at {MONGO_URI}")
        except Exception:
            cls.mongo_available = False
            cls.client = None
            cls.collection = None
            print("MongoDB not reachable. Using local persistent file storage for reports.")

    @classmethod
    def close(cls):
        if cls.client:
            cls.client.close()
            print("MongoDB connection closed.")

    @classmethod
    async def save_report(cls, report_data: Dict[str, Any]) -> str:
        """Saves a report to MongoDB if available, otherwise to local persistent storage."""
        now_iso = datetime.now(timezone.utc).isoformat()
        report_data["timestamp"] = now_iso

        # 1. Try MongoDB if available
        if cls.mongo_available and cls.collection is not None:
            try:
                result = await cls.collection.insert_one(report_data)
                return str(result.inserted_id)
            except Exception as e:
                print(f"MongoDB save failed ({e}), falling back to local storage.")
                cls.mongo_available = False

        # 2. Local File Storage Fallback
        try:
            reports = cls._read_local_reports()
            report_id = str(uuid.uuid4())
            record = dict(report_data)
            record["_id"] = report_id
            reports.insert(0, record)  # Most recent first
            cls._write_local_reports(reports)
            return report_id
        except Exception as e:
            print(f"Error saving report locally: {e}")
            return None

    @classmethod
    async def get_all_reports(cls) -> List[Dict[str, Any]]:
        """Fetches all reports from MongoDB or local storage."""
        # 1. Try MongoDB if available
        if cls.mongo_available and cls.collection is not None:
            try:
                reports = []
                async for document in cls.collection.find().sort("timestamp", -1):
                    document["_id"] = str(document.get("_id", ""))
                    if isinstance(document.get("timestamp"), datetime):
                        document["timestamp"] = document["timestamp"].isoformat()
                    reports.append(document)
                return reports
            except Exception as e:
                print(f"MongoDB fetch failed ({e}), reading from local storage.")
                cls.mongo_available = False

        # 2. Local File Storage Fallback
        return cls._read_local_reports()
