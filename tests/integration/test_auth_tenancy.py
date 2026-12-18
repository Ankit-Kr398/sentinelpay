"""Authentication, rate limiting, revocation and tenant isolation."""
import time

import jwt
import pytest
from sqlalchemy import text

from app.core.security import create_token, hash_api_key
from tests.integration.conftest import JWT_SECRET, PASSWORD

SCORE = "/api/v1/score"


def body(tx_id="1", **extra):
    return {"transaction_id": tx_id, "timestamp": 1000, "user_id": "alice", "amount": 50.0, **extra}


# ---- API keys ---------------------------------------------------------------------------

def test_missing_and_unknown_keys_get_401(env):
    assert env.client.post(SCORE, json=body()).status_code == 401
    fake = {"X-API-Key": "sk_live_" + "a" * 43}
    assert env.client.post(SCORE, json=body(), headers=fake).status_code == 401
    assert env.redis.get(f"apikey:{hash_api_key(fake['X-API-Key'])}") == "invalid"  # remembered briefly


def test_revoked_key_stops_working_immediately_despite_the_cache(env):
    t = env.tenant()
    assert env.client.post(SCORE, json=body("a"), headers=t.headers).status_code == 200
    assert env.redis.exists(f"apikey:{t.key_hash}") == 1  # cached now
    assert env.client.delete(f"/admin/api-keys/{t.key_id}", headers=t.admin).status_code == 204
    assert env.client.post(SCORE, json=body("b"), headers=t.headers).status_code == 401


def test_rate_limit_returns_429_and_resets_next_second(env):
    t = env.tenant(rps=2)
    codes = [env.client.post(SCORE, json=body(str(i)), headers=t.headers).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    env.now += 1
    assert env.client.post(SCORE, json=body("later"), headers=t.headers).status_code == 200


def test_429_has_a_retry_hint(env):
    t = env.tenant(rps=1)
    env.client.post(SCORE, json=body("1"), headers=t.headers)
    assert env.client.post(SCORE, json=body("2"), headers=t.headers).headers["Retry-After"] == "1"


def test_only_hashes_are_stored(env, session_factory):
    t = env.tenant()
    with session_factory() as db:
        key_hash = db.execute(text("SELECT key_hash FROM api_keys WHERE id = :i"), {"i": t.key_id}).scalar()
        password_hash = db.execute(text("SELECT password_hash FROM users WHERE id = :i"), {"i": t.admin_id}).scalar()
    assert key_hash == hash_api_key(t.key) and t.key not in key_hash
    assert password_hash.startswith("$argon2") and PASSWORD not in password_hash


def test_new_key_is_shown_once_and_works(env):
    t = env.tenant()
    created = env.client.post("/admin/api-keys", json={"label": "second"}, headers=t.admin)
    assert created.status_code == 201 and created.json()["key"].startswith("sk_live_")
    listing = env.client.get("/admin/api-keys", headers=t.admin).json()
    assert len(listing) == 2 and all("key" not in item for item in listing)
    assert env.client.post(SCORE, json=body(), headers={"X-API-Key": created.json()["key"]}).status_code == 200


# ---- Login and JWT ----------------------------------------------------------------------

def test_login_works_and_token_carries_role_and_merchant(env, session_factory):
    t = env.tenant()
    with session_factory() as db:
        email = db.execute(text("SELECT email FROM users WHERE id = :i"), {"i": t.analyst_id}).scalar()
    ok = env.client.post("/auth/login", json={"email": email.upper(), "password": PASSWORD})
    claims = jwt.decode(ok.json()["access_token"], JWT_SECRET, algorithms=["HS256"])
    assert (claims["role"], claims["merchant_id"], claims["sub"]) == ("analyst", t.merchant_id, t.analyst_id)


@pytest.mark.parametrize("email,password", [("nobody@x.example", PASSWORD), (None, "wrong password")])
def test_bad_login_gets_the_same_401(env, session_factory, email, password):
    t = env.tenant()
    if email is None:
        with session_factory() as db:
            email = db.execute(text("SELECT email FROM users WHERE id = :i"), {"i": t.admin_id}).scalar()
    response = env.client.post("/auth/login", json={"email": email, "password": password})
    assert (response.status_code, response.json()["detail"]) == (401, "Invalid email or password")


def test_expired_forged_and_missing_tokens_are_rejected(env):
    t = env.tenant()
    url = f"/api/v1/transactions/{env.add_transaction(t)}/label"
    payload = {"label": "FALSE_POSITIVE"}
    expired = create_token(JWT_SECRET, t.analyst_id, t.merchant_id, "analyst", minutes=-1)
    forged = create_token("another-secret-" + "y" * 40, t.analyst_id, t.merchant_id, "analyst")
    for headers in ({"Authorization": f"Bearer {expired}"}, {"Authorization": f"Bearer {forged}"}, {}):
        assert env.client.patch(url, json=payload, headers=headers).status_code == 401


# ---- Roles ------------------------------------------------------------------------------

def test_roles_limit_what_each_user_can_do(env):
    t = env.tenant()
    tx = env.add_transaction(t)
    label = {"label": "CONFIRMED_FRAUD"}
    assert env.client.post("/admin/merchants", json={"name": "x"}, headers=t.admin).status_code == 403
    assert env.client.post("/admin/api-keys", json={}, headers=t.analyst).status_code == 403
    assert env.client.patch(f"/api/v1/transactions/{tx}/label", json=label, headers=t.admin).status_code == 403
    assert env.client.post("/admin/api-keys", json={}).status_code == 401


def test_platform_admin_creates_a_merchant_and_its_first_admin(env):
    root = env.platform_admin_headers()
    merchant = env.client.post("/admin/merchants", json={"name": "New Shop"}, headers=root)
    assert merchant.status_code == 201
    env.merchants.append(merchant.json()["id"])
    user = {"email": "boss@newshop.example", "password": PASSWORD, "role": "merchant_admin",
            "merchant_id": merchant.json()["id"]}
    assert env.client.post("/admin/users", json=user, headers=root).status_code == 201
    assert env.client.post("/admin/users", json=user, headers=root).status_code == 409  # same email
    login = env.client.post("/auth/login", json={"email": user["email"], "password": PASSWORD})
    assert login.status_code == 200


def test_merchant_needs_a_valid_operating_point(env):
    root = env.platform_admin_headers()
    bad = env.client.post("/admin/merchants", json={"name": "x", "block_fpr": 0.03}, headers=root)
    assert bad.status_code == 422  # the model has no threshold for 3%


def test_merchant_admin_can_add_analysts_only_to_their_own_merchant(env):
    a, b = env.tenant(), env.tenant()
    new = {"email": f"n{time.time_ns()}@t.example", "password": PASSWORD, "role": "analyst"}
    assert env.client.post("/admin/users", json=new, headers=a.admin).status_code == 201
    other = {**new, "email": f"m{time.time_ns()}@t.example", "merchant_id": b.merchant_id}
    assert env.client.post("/admin/users", json=other, headers=a.admin).status_code == 403
    boss = {**new, "email": f"o{time.time_ns()}@t.example", "role": "merchant_admin"}
    assert env.client.post("/admin/users", json=boss, headers=a.admin).status_code == 403


# ---- Labels -----------------------------------------------------------------------------

def test_analyst_labels_and_relabels_a_transaction(env, session_factory):
    t = env.tenant()
    tx = env.add_transaction(t)
    url = f"/api/v1/transactions/{tx}/label"
    assert env.client.patch(url, json={"label": "CONFIRMED_FRAUD", "notes": "chargeback"},
                            headers=t.analyst).status_code == 200
    assert env.client.patch(url, json={"label": "FALSE_POSITIVE"}, headers=t.analyst).status_code == 200
    with session_factory() as db:
        rows = db.execute(text("SELECT actual_label, analyst_id::text FROM feedback_labels "
                               "WHERE transaction_id = :t"), {"t": tx}).all()
    assert rows == [(0, t.analyst_id)]


# ---- Tenant isolation -------------------------------------------------------------------

def test_merchant_cannot_label_another_merchants_transaction(env, session_factory):
    a, b = env.tenant(), env.tenant()
    tx = env.add_transaction(a)
    attack = env.client.patch(f"/api/v1/transactions/{tx}/label", json={"label": "FALSE_POSITIVE"}, headers=b.analyst)
    missing = env.client.patch("/api/v1/transactions/00000000-0000-0000-0000-000000000000/label",
                               json={"label": "FALSE_POSITIVE"}, headers=b.analyst)
    assert attack.status_code == missing.status_code == 404 and attack.json() == missing.json()
    with session_factory() as db:
        assert db.execute(text("SELECT count(*) FROM feedback_labels WHERE transaction_id = :t"), {"t": tx}).scalar() == 0


def test_merchant_cannot_revoke_another_merchants_key(env):
    a, b = env.tenant(), env.tenant()
    assert env.client.delete(f"/admin/api-keys/{a.key_id}", headers=b.admin).status_code == 404
    assert env.client.post(SCORE, json=body(), headers=a.headers).status_code == 200


def test_same_user_and_transaction_id_never_mix_between_merchants(env):
    a, b = env.tenant(), env.tenant()
    first = env.client.post(SCORE, json=body("same-id"), headers=a.headers).json()
    # B sends the same transaction and user: a fresh answer, not A's stored one and not a 409.
    second = env.client.post(SCORE, json={**body("same-id"), "amount": 999.0}, headers=b.headers)
    assert second.status_code == 200 and second.json() != first
    histories = {m: list(env.redis.scan_iter(f"t2:{m}:u:*:txs")) for m in (a.merchant_id, b.merchant_id)}
    assert all(len(h) == 1 for h in histories.values())
    assert env.redis.zcard(histories[a.merchant_id][0]) == 1
