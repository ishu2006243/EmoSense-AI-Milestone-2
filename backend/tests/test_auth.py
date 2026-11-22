import pytest
from fastapi.testclient import TestClient


def test_register_success(client: TestClient):
    payload = {
        "name": "Jordan Lee",
        "email": "jordan.lee@example.com",
        "password": "SecurePassword123!",
        "confirm_password": "SecurePassword123!"
    }
    response = client.post("/register", json=payload)
    assert response.status_code == 201
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["user"]["email"] == "jordan.lee@example.com"
    assert data["user"]["name"] == "Jordan Lee"
    assert "id" in data["user"]


def test_register_duplicate_email(client: TestClient):
    payload = {
        "name": "Jordan Duplicate",
        "email": "jordan.lee@example.com",
        "password": "SecurePassword123!",
        "confirm_password": "SecurePassword123!"
    }
    response = client.post("/register", json=payload)
    assert response.status_code == 400
    assert "already exists" in response.json()["detail"].lower()


def test_register_password_mismatch(client: TestClient):
    payload = {
        "name": "Mismatch User",
        "email": "mismatch@example.com",
        "password": "Password123!",
        "confirm_password": "DifferentPassword456!"
    }
    response = client.post("/register", json=payload)
    assert response.status_code == 422


def test_register_short_password(client: TestClient):
    payload = {
        "name": "Short Pwd",
        "email": "short@example.com",
        "password": "short",
        "confirm_password": "short"
    }
    response = client.post("/register", json=payload)
    assert response.status_code == 422


def test_login_success(client: TestClient):
    response = client.post("/login", json={
        "email": "jordan.lee@example.com",
        "password": "SecurePassword123!"
    })
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["user"]["email"] == "jordan.lee@example.com"


def test_login_wrong_password(client: TestClient):
    response = client.post("/login", json={
        "email": "jordan.lee@example.com",
        "password": "WrongPassword!"
    })
    assert response.status_code == 401
    assert "invalid email or password" in response.json()["detail"].lower()


def test_login_nonexistent_email(client: TestClient):
    response = client.post("/login", json={
        "email": "does.not.exist@example.com",
        "password": "Password123!"
    })
    assert response.status_code == 401


def test_me_authenticated(client: TestClient, auth_headers):
    response = client.get("/me", headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["email"] == "alex.mercer@example.com"
    assert data["name"] == "Alex Mercer"


def test_me_unauthenticated(client: TestClient):
    response = client.get("/me")
    assert response.status_code == 401


def test_me_invalid_token(client: TestClient):
    response = client.get("/me", headers={"Authorization": "Bearer invalid_or_corrupt_jwt_token"})
    assert response.status_code == 401
