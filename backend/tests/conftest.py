import os
import sys
import sqlite3
import pytest
from fastapi.testclient import TestClient

# Ensure backend root is in Python path
backend_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)

import database
from main import app

# Create an in-memory/temp isolated sqlite database for testing
TEST_DB_PATH = os.path.join(backend_path, "tests", "test_emosense.db")

def setup_test_db():
    if os.path.exists(TEST_DB_PATH):
        try:
            os.remove(TEST_DB_PATH)
        except Exception:
            pass

    conn = sqlite3.connect(TEST_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    database._init_sqlite_schema(conn)
    conn.close()


@pytest.fixture(scope="session", autouse=True)
def configure_test_environment():
    setup_test_db()
    # Force database manager to use test sqlite DB
    database.db_manager.db_type = "sqlite"
    database.ACTIVE_DB_TYPE = "sqlite"

    def get_test_conn():
        conn = sqlite3.connect(TEST_DB_PATH, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    database.db_manager.get_raw_connection = get_test_conn
    yield
    if os.path.exists(TEST_DB_PATH):
        try:
            os.remove(TEST_DB_PATH)
        except Exception:
            pass


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def registered_user(client):
    payload = {
        "name": "Alex Mercer",
        "email": "alex.mercer@example.com",
        "password": "Password123!",
        "confirm_password": "Password123!"
    }
    resp = client.post("/register", json=payload)
    if resp.status_code == 201:
        return resp.json()
    # If already registered in session
    login_resp = client.post("/login", json={"email": "alex.mercer@example.com", "password": "Password123!"})
    return login_resp.json()


@pytest.fixture
def auth_headers(registered_user):
    token = registered_user["access_token"]
    return {"Authorization": f"Bearer {token}"}
