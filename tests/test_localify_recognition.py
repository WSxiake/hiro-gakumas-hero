"""DMM Localify 的插件配置、OCR 识别和危险按钮回归。"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from hiro.loop import comm_error
from hiro.vision.localify_text import recognition, translated_boxes

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "localify-recognition"
PLUGIN = "localify-recognition"


@pytest.fixture
def localify(tmp_path, monkeypatch):
    monkeypatch.setenv("HIRO_HOME", str(tmp_path))
    installed = tmp_path / "plugins" / PLUGIN
    shutil.copytree(EXAMPLE, installed)
    data = tmp_path / "plugin-data" / PLUGIN
    data.mkdir(parents=True)
    recognition.cache_clear()
    yield installed, data
    recognition.cache_clear()


def test_language_switch_from_native_panel(localify, tmp_path):
    installed, data = localify
    source = tmp_path / "genericTrans"
    source.mkdir()
    (source / "test.json").write_text(
        json.dumps({"テスト項目": "离线识别测试", "別物": "重复词", "違う物": "重复词"}, ensure_ascii=False),
        encoding="utf-8",
    )

    def panel(*events):
        requests = [
            json.dumps({"jsonrpc": "2.0", "id": n, "method": "event", "params": params})
            for n, params in enumerate(events)
        ]
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(installed / "panel.py")],
            cwd=installed,
            env={**os.environ, "HIRO_PLUGIN_DATA": str(data)},
            input="\n".join(requests) + "\n",
            check=True,
            capture_output=True,
            encoding="utf-8",
        )
        assert len(result.stdout.splitlines()) == len(events)
        assert all("result" in json.loads(line) for line in result.stdout.splitlines())

    rows = [("离线识别测试", 0.96, (44, 34, 121, 56)), ("重复词", 0.81, (2, 3, 4, 5))]
    panel({"id": "generic-trans", "value": str(source)}, {"id": "language-zh"})
    assert translated_boxes(rows) is rows  # 未同意
    manifest = json.loads((installed / "plugin.json").read_text(encoding="utf-8"))
    (installed.parent / "approved.json").write_text(
        json.dumps({PLUGIN: {"command": manifest["command"]}}), encoding="utf-8"
    )
    recognition.cache_clear()
    assert translated_boxes(rows) == [("テスト項目", *rows[0][1:]), rows[1]]
    panel({"id": "language-ja"})
    recognition.cache_clear()
    assert translated_boxes(rows) is rows


def test_communication_error_does_not_click_return_title(localify):
    installed, data = localify
    manifest = json.loads((installed / "plugin.json").read_text(encoding="utf-8"))
    (installed.parent / "approved.json").write_text(
        json.dumps({PLUGIN: {"command": manifest["command"]}}), encoding="utf-8"
    )
    (data / "recognition.json").write_text('{"mode": "zh", "terms": {}}', encoding="utf-8")
    title = ("通信错误", 0.99, (70, 950, 180, 990))
    back = ("返回标题", 0.99, (140, 1130, 270, 1170))
    retry = ("重试", 0.99, (470, 1130, 530, 1170))
    body = ("通信期间发生错误", 0.99, (50, 1020, 290, 1060))
    clicks = []

    def click(x, y):
        clicks.append((x, y))

    error = translated_boxes([title, body, back, retry], full_screen=True)
    assert comm_error.handle(error, click, sleep=lambda _: None) == "retry"
    assert clicks == [(500, 1150)]

    kicked = ("由于在其他设备上登录或访问令牌已过期，返回标题页。", 0.98, (50, 1020, 490, 1060))
    error = translated_boxes([title, kicked, back], full_screen=True)
    assert "アクセストークン" in error[1][0]
    assert comm_error.handle(error, click, sleep=lambda _: None) == "unknown"
    assert clicks == [(500, 1150)]
