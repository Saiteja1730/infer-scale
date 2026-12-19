def test_register_login_and_me(client):
    response = client.post(
        "/api/v1/auth/register",
        json={"email": "New.User@Example.com", "password": "password123", "full_name": "New User"},
    )
    assert response.status_code == 201
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "new.user@example.com"
    assert "hashed_password" not in body["user"]

    token = body["access_token"]
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "new.user@example.com"

    login = client.post(
        "/api/v1/auth/login",
        json={"email": "new.user@example.com", "password": "password123"},
    )
    assert login.status_code == 200
    assert login.json()["access_token"]


def test_duplicate_email_conflicts(client):
    payload = {"email": "dupe@example.com", "password": "password123"}
    assert client.post("/api/v1/auth/register", json=payload).status_code == 201
    second = client.post("/api/v1/auth/register", json=payload)
    assert second.status_code == 409
    error = second.json()["error"]
    assert error["code"] == "conflict"
    assert error["request_id"]


def test_wrong_password_and_unknown_user_share_a_message(client):
    client.post(
        "/api/v1/auth/register",
        json={"email": "known@example.com", "password": "password123"},
    )
    wrong = client.post(
        "/api/v1/auth/login", json={"email": "known@example.com", "password": "nope-nope"}
    )
    unknown = client.post(
        "/api/v1/auth/login", json={"email": "ghost@example.com", "password": "password123"}
    )
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_missing_and_invalid_tokens(client):
    missing = client.get("/api/v1/auth/me")
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "unauthorized"
    assert missing.headers["www-authenticate"] == "Bearer"

    invalid = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert invalid.status_code == 401


def test_short_password_is_a_validation_error(client):
    response = client.post(
        "/api/v1/auth/register", json={"email": "short@example.com", "password": "short"}
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert any("password" in detail["field"] for detail in error["details"])


def test_response_carries_request_id_header(client):
    response = client.get("/health", headers={"X-Request-ID": "req_from_client_123"})
    assert response.headers["X-Request-ID"] == "req_from_client_123"
