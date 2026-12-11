"""将已授权的 Localify 插件词表接到识别层。"""

import json
from functools import lru_cache

PLUGIN = "localify-recognition"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def recognition():
    from hiro.cli.home import hiro_home

    home = hiro_home()
    plugins = home / "plugins"
    folder = plugins / PLUGIN
    try:
        manifest = _read(folder / "plugin.json")
        approval = _read(plugins / "approved.json").get(PLUGIN, {})
        command = manifest.get("command")
        if not command or approval.get("command") != command:
            return None
        config = _read(home / "plugin-data" / PLUGIN / "recognition.json")
        if config.get("mode") != "zh" or not isinstance(config.get("terms"), dict):
            return None

        from hiro.vision.localify_rules import Recognition

        names_file = folder / "card-names.json"
        names = _read(names_file) if names_file.is_file() else {"idols": {}, "supports": {}}
        return Recognition(config, names)
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return None


def translated_boxes(boxes, *, full_screen=False):
    active = recognition()
    translated = active.boxes(boxes) if active else boxes
    return localized_screen_boxes(translated) if full_screen else translated


def localized_screen_boxes(boxes, *, y_offset=0):
    """应用依赖画面位置的词表，保留调用方的原始坐标系。"""
    active = recognition()
    return active.screen_boxes(boxes, y_offset=y_offset) if active is not None else boxes
