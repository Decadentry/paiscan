import json

import numpy as np
import pytest
import torch
from PIL import Image

from paiscan import cli
from paiscan.models import PAIModel, build
from paiscan.scan import scan_image
from paiscan.weights import MODEL_SPECS, sha256_file, weights_url


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    return PAIModel("tiny", build("resnet18"), 32)


def test_specs_pinned():
    assert set(MODEL_SPECS) == {"resnet50", "efficientnet_b3", "convnext_tiny"}
    for s in MODEL_SPECS.values():
        assert len(s.sha256) == 64
        assert weights_url(s).startswith("https://huggingface.co/geraldOslo/pai-meets-ai/resolve/")


def test_sha256(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_build_strict_load_roundtrip():
    a = build("resnet18")
    b = build("resnet18", {"model_state_dict": a.state_dict()})
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(a(x), b(x))
    with pytest.raises(RuntimeError):
        build("resnet18", {"bogus": torch.zeros(1)})


def test_scan_image_shapes(tiny_model):
    g = np.random.default_rng(0).random((60, 90)).astype(np.float32)
    r = scan_image(g, [tiny_model, PAIModel("tiny2", tiny_model.net, 32)], pixel_size_mm=0.4, keep_features=True)
    assert r.probs["tiny"].shape == (len(r.boxes), 5)
    assert np.allclose(r.probs["tiny"].sum(1), 1, atol=1e-5)
    assert r.feats["tiny"].shape[0] == len(r.boxes)
    s = r.image_score("ensemble", "max")
    assert 0 <= s <= 1 and s == pytest.approx(r.window_scores("tiny").max(), abs=1e-6)
    w = scan_image(g, [tiny_model], pixel_size_mm=None)
    assert len(w.boxes) == 1


def test_cli_grid(capsys):
    assert cli.main(["grid", "--height", "440", "--width", "690"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["window_px"] == 231 and out["n_windows"] == 15


def test_cli_errors(tmp_path, capsys):
    assert cli.main(["grid", "--height", "0", "--width", "10"]) == 2
    assert cli.main(["scan", str(tmp_path / "none.tif")]) == 2
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(tmp_path / "a.png")
    assert cli.main(["scan", str(tmp_path / "a.png"), "--pixel-size", "-1"]) == 2
    with pytest.raises(SystemExit):
        cli.main(["scan"])


def test_cli_evaluate(tmp_path, capsys):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    s = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, 80), 0, 1)
    f = tmp_path / "s.csv"
    rows = [f"{a},{b},{i // 2}" for i, (a, b) in enumerate(zip(y, s, strict=True))]
    f.write_text("label,score,patient\n" + "\n".join(rows))
    assert cli.main(["evaluate", str(f), "--group", "patient", "--n-boot", "100"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["auroc"] > 0.8 and out["auroc_ci95"][0] <= out["auroc"] <= out["auroc_ci95"][1]
    bad = tmp_path / "bad.csv"
    bad.write_text("label,score\n2,0.5\n0,0.1\n")
    assert cli.main(["evaluate", str(bad)]) == 2
    bad.write_text("label,score\n1,1.5\n0,0.1\n")
    assert cli.main(["evaluate", str(bad)]) == 2
    assert cli.main(["evaluate", str(bad), "--score", "nope"]) == 2


def test_cli_evaluate_malformed(tmp_path):
    cases = {
        "frac.csv": "label,score\n0.6,0.5\n0.4,0.1\n",
        "str.csv": "label,score\nyes,0.5\nno,0.1\n",
        "nan.csv": "label,score\n1,\n0,0.1\n",
        "one.csv": "label,score\n1,0.5\n1,0.1\n",
        "head.csv": "label,score\n",
        "empty.csv": "",
    }
    for name, text in cases.items():
        f = tmp_path / name
        f.write_text(text)
        assert cli.main(["evaluate", str(f)]) == 2, name
    g = tmp_path / "g.csv"
    g.write_text("label,score,pid\n1,0.9,a\n0,0.1,\n1,0.8,b\n0,0.2,c\n")
    assert cli.main(["evaluate", str(g), "--group", "nope"]) == 2
    assert cli.main(["evaluate", str(g), "--group", "pid"]) == 2


def test_cli_non_image_and_bad_args(tmp_path):
    f = tmp_path / "x.tif"
    f.write_text("not an image")
    assert cli.main(["scan", str(f), "--cache", str(tmp_path / "nocache"), "--model", "resnet50"]) == 2
    assert not (tmp_path / "nocache").exists()
    assert cli.main(["grid", "--height", "440", "--width", "690", "--stride", "3"]) == 2
    assert cli.main(["grid", "--height", "440", "--width", "690", "--pixel-size", "nan"]) == 2
    with pytest.raises(SystemExit):
        cli.main(["scan", str(f), "--top", "0"])


def test_bad_cached_weights_are_quarantined(tmp_path):
    from paiscan.weights import fetch_weights

    (tmp_path / "resnet50_best.pth").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_weights("resnet50", tmp_path)
    assert not (tmp_path / "resnet50_best.pth").exists()
    assert (tmp_path / "resnet50_best.corrupt").exists()
