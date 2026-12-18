import sys

from fastapi.testclient import TestClient

from app.main import create_app, make_redis
from tests.integration.conftest import JWT_SECRET


def test_thread_switch_interval_can_be_set_from_the_environment(tiny_model, session_factory, monkeypatch):
    original = sys.getswitchinterval()
    monkeypatch.setenv("PY_SWITCH_INTERVAL", "0.0005")
    try:
        app = create_app(tiny_model, make_redis("redis://127.0.0.1:6379/0"), pepper="p", secret=JWT_SECRET,
                         session_factory=session_factory)
        with TestClient(app):
            assert sys.getswitchinterval() == 0.0005
    finally:
        sys.setswitchinterval(original)
    assert sys.getswitchinterval() == original
