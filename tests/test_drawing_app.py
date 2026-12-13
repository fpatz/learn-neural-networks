"""The drawing-memory (RNN) page: API round trip from build to duet."""

import pytest

from learn_neural_networks import drawings as D
from learn_neural_networks.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "MINE_FILE", tmp_path / "mine.json")
    app = create_app()
    app.testing = True
    return app.test_client()


def test_pages(client):
    for path in ["/", "/images", "/text", "/drawing", "/corpus"]:
        assert client.get(path).status_code == 200, path
    assert b"/drawing" in client.get("/").data


def test_page_and_archives(client):
    assert client.get("/drawing").status_code == 200
    archives = client.get("/api/drawing/archives").get_json()["archives"]
    keys = [a["key"] for a in archives]
    assert "loops" in keys and keys[-1] == "mine"
    assert all(a["count"] > 0 and a["thumbs"] for a in archives if a["key"] != "mine")


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_build_step_train_generate(client, cell):
    res = client.post("/api/drawing/build", json={"cell": cell, "hidden": 8, "mixtures": 2, "archives": ["loops"], "seed": 1})
    assert res.status_code == 200, res.get_json()
    meta = res.get_json()
    assert meta["config"]["cell"] == cell and meta["n_params"] > 0

    step = client.post("/api/drawing/step", json={}).get_json()
    n = len(step["trace"]["loss_pos"])
    assert len(step["window"]["pos"]) == n + 1 and len(step["window"]["target"]) == n
    assert len(step["reach"]) == n
    assert ("gates" in step["trace"] and step["trace"]["gates"] is not None) == (cell == "lstm")
    assert step["counters"]["step"] == 1

    train = client.post("/api/drawing/train", json={"steps": 3}).get_json()
    assert train["counters"]["step"] == 4

    gen = client.post("/api/drawing/generate", json={"steps": 40, "seed": 3}).get_json()
    assert len(gen["pos"]) == len(gen["lifted"]) == len(gen["h"]["v"]) == 40
    assert all(0 <= v <= 1 for p in gen["pos"] for v in p)

    # duet: the network reads a stroke, then answers
    stroke = [[0.3 + 0.01 * i, 0.5] for i in range(20)]
    duet = client.post("/api/drawing/generate", json={"prime": [stroke], "until_lift": True, "steps": 60}).get_json()
    assert 1 <= len(duet["pos"]) <= 60 and duet["start"] is None

    ins = client.post("/api/drawing/inspect", json={"source": "waves", "index": 0}).get_json()
    assert len(ins["trace"]["loss_pos"]) == len(ins["pos"]) - 1


def test_my_drawings(client):
    stroke = [[0.2, 0.2], [0.5, 0.25], [0.6, 0.6]]
    assert client.post("/api/drawing/mine", json={"strokes": [stroke]}).get_json()["count"] == 1
    assert client.post("/api/drawing/mine", json={"strokes": [[[0.1, 0.1]]]}).status_code == 400
    res = client.post("/api/drawing/build", json={"archives": ["mine"], "hidden": 8})
    assert res.status_code == 200
    assert client.post("/api/drawing/mine/delete", json={"index": 0}).get_json()["count"] == 0
    assert client.post("/api/drawing/build", json={"archives": ["mine"]}).status_code == 409
