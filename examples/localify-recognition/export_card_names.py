"""Rebuild the bundled card names from the installed game master and DMM Localify."""

import argparse
import json
import sqlite3
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def translated_rows(directory, table):
    return {row["id"]: row for row in read(directory / f"{table}.json")["data"]}


def export(master, translations):
    database = (master / read(master / "current.json")["game_db"]).resolve()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        characters = translated_rows(translations, "Character")
        idol_names = {
            cid: {
                "ja": last + first,
                "zh": characters.get(cid, {}).get("lastName", last) + characters.get(cid, {}).get("firstName", first),
            }
            for cid, last, first in db.execute("SELECT id, lastName, firstName FROM Character")
        }
        result = {"schema": 1, "idols": {}, "supports": {}}
        for table, field in (("IdolCard", "idols"), ("SupportCard", "supports")):
            names = translated_rows(translations, table)
            extra = ", characterId" if field == "idols" else ""
            for cid, ja, *character in db.execute(f"SELECT id, name{extra} FROM {table} ORDER BY id"):
                zh = names.get(cid, {}).get("name")
                row = {"ja": ja, "zh": zh or None}
                if character:
                    row["character"] = {"id": character[0], **idol_names[character[0]]}
                result[field][cid] = row
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--master-trans", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("card-names.json"))
    args = parser.parse_args()
    data = export(args.master, args.master_trans)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for field in ("idols", "supports"):
        rows = data[field]
        print(f"{field}: {sum(bool(row['zh']) for row in rows.values())}/{len(rows)} translated")


if __name__ == "__main__":
    main()
