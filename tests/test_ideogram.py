from __future__ import annotations

import io
from dataclasses import replace
from unittest.mock import Mock

import pytest
from PIL import Image

from media_gen.catalog import MODELS
from media_gen.requests import image_params
from media_gen.worker import _load_backend

from .test_edits import edit, png

MODEL = MODELS["ideogram-4.6-dev"]


def test_catalog_and_defaults():
    (pack,) = MODEL.resolved_manifests()
    assert pack.repo_id == "ideogram-ai/Ideogram-4.6-dev"
    assert {f.path.split("/")[0] for f in pack.files} == {
        "model_licenses", "text_encoder", "tokenizer", "transformer", "vae",
    }
    assert MODEL.max_references == 3
    params = image_params({"prompt": "blue sky"}, MODEL)
    assert (params["width"], params["height"], params["steps"]) == (1024, 1024, 12)
    assert image_params({"prompt": "sky", "size": "1536x256"}, MODEL)["width"] == 1536


def test_bad_requests_rejected_before_load(make_client):
    client = make_client(models={MODEL.id: replace(MODEL, manifests=())})
    for param, value in [("guidance", 2), ("size", "256x1552")]:
        response = client.post(
            "/v1/images/generations", json={"model": MODEL.id, "prompt": "blue sky", param: value}
        )
        assert response.status_code == 400
        assert response.json()["error"]["param"] == param
    # The second reference fits 6:1 before the pipeline rounds 272 down to 256, but not after.
    for size in [(255, 512), (1600, 272)]:
        response = edit(client, [png(), png(size)], model=MODEL.id)
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "image"


def test_worker_uses_local_weights_and_cpu_schedule(tmp_path, monkeypatch):
    # Optional engine contract test: no GPU, network or real weights required.
    ideogram = pytest.importorskip("ideogram4")
    import torch

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    pipeline = Mock(return_value=[Image.new("RGB", (512, 256))])
    load = Mock(return_value=pipeline)
    monkeypatch.setattr(ideogram.Ideogram4_6Pipeline, "from_pretrained", load)
    worker = _load_backend({"backend": MODEL.backend, "paths": [str(tmp_path)]})
    options = load.call_args.kwargs
    assert options["config"].weights_repo == str(tmp_path)
    assert options["device"] == "mps" and options["dtype"] == torch.bfloat16

    params = image_params({"prompt": "blue sky", "size": "512x256", "seed": 5, "n": 2}, MODEL)
    progress = []
    result = worker.run(params, progress.append)
    assert result["seed"] == 5 and len(result["images"]) == 2
    assert progress == [50, 100]
    assert [c.kwargs["seed"] for c in pipeline.call_args_list] == [5, 6]
    assert pipeline.call_args.kwargs["reference_images"] == [[]]
    t = Mock()
    t.cpu.return_value = torch.tensor([0.5])
    assert 0 < pipeline.call_args.kwargs["schedule"](t).item() < 1

    path = tmp_path / "ref.png"
    path.write_bytes(png())
    result = worker.run({**params, "n": 1, "image_paths": [path], "output_format": "webp"}, progress.append)
    [[reference]] = pipeline.call_args.kwargs["reference_images"]
    assert reference.size == (320, 256) and reference.mode == "RGB"
    assert pipeline.call_args.kwargs["num_steps"] == 12
    assert Image.open(io.BytesIO(result["images"][0])).format == "WEBP"
