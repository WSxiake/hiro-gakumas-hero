"""初星助手的语言设置面板，使用本机 DMM Localify 词表。"""

import json
import os
import re
import sqlite3
import sys
import tempfile
import unicodedata
from pathlib import Path

FIELD = re.compile(r"\{([0-9]+)(?::[^{}]+)?\}")
DATA = Path(os.environ["HIRO_PLUGIN_DATA"]) / "recognition.json"


def key(text):
    text = re.sub(r"<[^>]+>", "", text).replace("[__split__]", "").replace(r"\n", "")
    return "".join(unicodedata.normalize("NFKC", text).split())


def translation_source():
    folder = read_settings().get("generic_trans", "")
    if not folder or not Path(folder).is_dir():
        raise ValueError("请填写 DMM 汉化插件的 local-files/genericTrans 目录")
    return Path(folder)


def master_names(generic_trans):
    """按游戏原有 ID 对齐 DMM 主数据译名与日文原名。"""
    master = Path(os.environ["HIRO_HOME"]) / "master"
    current = json.loads((master / "current.json").read_text(encoding="utf-8"))
    db = (master / current["game_db"]).resolve()
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as connection:
        for table in ("IdolCard", "SupportCard", "ProduceCard", "ProduceDrink", "ProduceItem"):
            source = generic_trans.parent / "masterTrans" / f"{table}.json"
            rows = json.loads(source.read_text(encoding="utf-8-sig"))["data"]
            columns = ("id", "upgradeCount") if table == "ProduceCard" else ("id",)
            names = {
                tuple(row[:-1]): row[-1]
                for row in connection.execute(f"SELECT {', '.join(columns)}, name FROM {table}")
            }
            for row in rows:
                if isinstance(row.get("name"), str) and (ja := names.get(tuple(row.get(c) for c in columns))):
                    yield ja, row["name"]


def load_dictionary():
    variants = {}
    numeric = {}
    japanese = set()
    source = translation_source()
    for path in sorted(source.rglob("*.json")):
        if "lyrics" in path.parts:
            continue
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, dict):
            continue
        for ja, zh in entries.items():
            if not isinstance(zh, str):
                continue
            original, translated = key(ja), key(zh)
            if any(c in original or c in translated for c in "{}"):
                fields = set(FIELD.findall(translated))
                if (
                    fields
                    and fields == set(FIELD.findall(original))
                    and len(FIELD.sub("", translated)) >= 2
                    and not any(c in FIELD.sub("", original + translated) for c in "{}")
                ):
                    numeric.setdefault(FIELD.sub(r"{\1}", translated), set()).add(original)
                continue
            if original and translated:
                japanese.add(original)
                if original != translated:
                    variants.setdefault(translated, set()).add(original)
    count = 0
    try:
        for ja, zh in master_names(source):
            original, translated = key(ja), key(zh)
            if original and translated:
                japanese.add(original)
                if original != translated:
                    variants.setdefault(translated, set()).add(original)
                    count += 1
    except (OSError, KeyError, ValueError, sqlite3.Error):
        count = 0
    terms = {zh: next(iter(matches)) for zh, matches in variants.items() if len(matches) == 1 and zh not in japanese}
    if not terms:
        raise ValueError("未读取到汉化词表，请检查 DMM 汉化插件目录")
    return {
        "terms": terms,
        "numeric": {zh: next(iter(matches)) for zh, matches in numeric.items() if len(matches) == 1},
        "master_pairs": count,
    }


def read_settings():
    try:
        return json.loads(DATA.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=DATA.parent, delete=False) as out:
        stage = Path(out.name)
        try:
            json.dump(settings, out, ensure_ascii=False)
            out.close()
            stage.replace(DATA)
        finally:
            stage.unlink(missing_ok=True)


def panel():
    settings = read_settings()
    active = settings.get("mode") == "zh"
    children = [
        {"type": "heading", "text": "游戏画面识别语言"},
        {
            "type": "input",
            "id": "generic-trans",
            "value": settings.get("generic_trans", ""),
            "placeholder": "DMM 本地汉化的 local-files/genericTrans 目录，输入后按回车",
        },
        {
            "type": "row",
            "children": [
                {"type": "button", "id": "language-ja", "text": "日文", "variant": "" if active else "primary"},
                {"type": "button", "id": "language-zh", "text": "汉化", "variant": "primary" if active else ""},
            ],
        },
        {"type": "text", "variant": "muted", "text": "切换后请在下一次运行任务时验证。"},
    ]
    return {"tree": {"type": "column", "children": children}}


def main():
    for line in sys.stdin:
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        try:
            method = request.get("method")
            if method == "event":
                event = request.get("params", {})
                action = event.get("id")
                settings = read_settings()
                if action == "generic-trans":
                    settings["generic_trans"] = event.get("value", "").strip().strip('"')
                elif action == "language-ja":
                    settings = {"mode": "ja", "generic_trans": settings.get("generic_trans", "")}
                elif action == "language-zh":
                    settings.update({"mode": "zh", **load_dictionary()})
                else:
                    raise ValueError("不支持的识别语言切换")
                save_settings(settings)
            elif method != "panel.render":
                raise ValueError("不支持的插件请求")
            reply["result"] = panel()
        except (OSError, ValueError) as exc:
            reply["error"] = {"code": -32000, "message": str(exc)}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
