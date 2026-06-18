def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["ocr_loaded"] is True


def test_extract_no_file(client):
    resp = client.post("/api/extract")
    assert resp.status_code == 422


def test_extract_success_json(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "json"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert "messages" in data["data"]
    assert data["stats"]["total"] > 0


def test_extract_success_text(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "text"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["text"] is not None
    assert "data" not in data


def test_extract_success_both(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "both"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["data"] is not None
    assert data["text"] is not None


def test_extract_invalid_format(client, test_image_bytes):
    resp = client.post(
        "/api/extract",
        files={"image": ("test.png", test_image_bytes, "image/png")},
        data={"format": "xml"}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
