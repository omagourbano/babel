"""Teste leve da Web UI — serve a página sem carregar modelos."""

import pytest

pytest.importorskip("fastapi")


def test_index_served():
    from fastapi.testclient import TestClient

    from babel.web.server import create_app

    app = create_app()
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "Babel" in r.text


def test_routes_registered():
    from babel.web.server import create_app

    app = create_app()
    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/" in paths
    assert "/ws" in paths
