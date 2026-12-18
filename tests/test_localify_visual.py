"""合成图块验证本地学习的范围与读写，不使用任何游戏截图。"""

import time
from unittest.mock import Mock

from hiro.vision import localify_visual as visual

import numpy as np
import pytest

pytestmark = [pytest.mark.play_free, pytest.mark.synthetic]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HIRO_HOME", str(tmp_path))
    monkeypatch.delenv("HIRO_LOCALIFY_LEARN", raising=False)
    visual.image_template.cache_clear()
    monkeypatch.setattr(visual, "_pending", {})
    tick = Mock(return_value=1.0)
    monkeypatch.setattr(time, "monotonic", tick)
    yield tick
    visual.image_template.cache_clear()


def action():
    img = np.zeros((1280, 720, 3), dtype=np.uint8)
    img[955:1035, 320:400] = (210, 40, 90)
    img[977:1014, 353:379] = 255
    img[1062:1099, 300:420] = 255
    return img, [("请选择行动", 0.99, (250, 850, 470, 890)), ("营业", 0.96, (330, 1060, 390, 1092))]


def test_only_learns_icon_and_can_reload(cache):
    img, rows = action()
    visual._learn(img, rows)
    assert not visual._learn_dir().exists()
    cache.return_value = 1.1
    visual._learn(img, rows)
    assert not visual._learn_dir().exists()
    cache.return_value = 1.5
    visual._learn(img.copy(), rows)
    assert [p.name for p in visual._learn_dir().iterdir()] == ["sales.png"]
    visual.image_template.cache_clear()
    assert np.array_equal(visual.image_template("sales"), img[955:1035, 320:400])
    assert visual.locate(img[840:1120], "sales", (0, 78, 720, 212)) == (360, 155)


@pytest.mark.parametrize(
    "case", ["disabled", "missing", "weak", "different", "wrong_region", "expired", "payment", "blank", "wrong_size"]
)
def test_rejects_unverified(cache, monkeypatch, case):
    img, rows = action()
    visual._learn(img, rows)
    cache.return_value = 2.0
    if case == "disabled":
        monkeypatch.setenv("HIRO_LOCALIFY_LEARN", "0")
    if case == "missing":
        rows = rows[1:]
    if case == "weak":
        rows[1] = ("营业", 0.40, rows[1][2])
    if case == "different":
        img[955:1035, 320:400] = img[955:1035, 320:400][:, ::-1].copy()
    if case == "wrong_region":
        rows[1] = ("营业", 0.99, (330, 600, 390, 650))
    if case == "expired":
        cache.return_value = 21.0
    if case == "payment":
        rows[1] = ("确定", 0.99, rows[1][2])
    if case == "blank":
        img[:] = 0
    if case == "wrong_size":
        img = img[:1150]
    visual._learn(img, rows)
    assert not visual._learn_dir().exists()


def test_bad_cache_does_not_break_matching(cache):
    visual._learn_dir().mkdir(parents=True)
    (visual._learn_dir() / "sales.png").write_bytes(b"broken")
    assert visual.image_template("sales") is None


def test_reject_failed_audition_next(cache, monkeypatch):
    monkeypatch.setattr(visual, "locate", lambda *_: (360, 1130))
    rows = [("不合格", 1.0, (40, 130, 135, 170)), ("再挑戦", 1.0, (90, 1100, 170, 1160))]
    visual.nia_boxes(np.zeros((1280, 720, 3), np.uint8), rows)
    assert "次へ" not in [t for t, _, _ in rows]


def test_only_use_visual_fallback_with_evidence(cache, monkeypatch):
    from hiro.vision import localify_text, ocr

    monkeypatch.setattr(ocr, "_raw_ocr_boxes", Mock(side_effect=RuntimeError("offline")))
    monkeypatch.setattr(localify_text, "recognition", lambda: object())
    img, rows = action()
    visual._learn(img, rows)
    cache.return_value = 1.5
    visual._learn(img, rows)
    band = img[840:1120]
    assert "営業" in {t for t, _, _ in ocr.ocr_boxes(band)}
    with pytest.raises(RuntimeError, match="offline"):
        ocr.ocr_boxes(np.zeros_like(band))
    monkeypatch.setattr(localify_text, "recognition", lambda: None)
    with pytest.raises(RuntimeError, match="offline"):
        ocr.ocr_boxes(band)
