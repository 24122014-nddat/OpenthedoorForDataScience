"""Fetch and cache Riot Data Dragon Season 15 (15.4.1) champion and item metadata.

This script downloads official champion and item JSON definitions from Riot Data Dragon
and exports lightweight CSV lookup tables under `src/data/` so all team notebooks
can reproduce D1 (Combining data) offline without network dependency.
"""

from pathlib import Path
import json
import urllib.request
import pandas as pd


DDRAGON_VERSION = "15.4.1"
CHAMP_URL = f"https://ddragon.leagueoflegends.com/cdn/{DDRAGON_VERSION}/data/en_US/champion.json"
ITEM_URL = f"https://ddragon.leagueoflegends.com/cdn/{DDRAGON_VERSION}/data/en_US/item.json"

T3_BOOTS_NAMES = {
    "Armored Advance",
    "Chainlaced Crushers",
    "Crimson Lucidity",
    "Forever Forward",
    "Gunmetal Greaves",
    "Spellslinger's Shoes",
    "Swiftmarch",
}

DEFENSIVE_BOOTS_NAMES = {
    "Plated Steelcaps",
    "Mercury's Treads",
    "Armored Advance",
    "Chainlaced Crushers",
}


def fetch_json(url: str) -> dict:
    """Download and parse JSON from a URL."""
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_champions_df(champ_json: dict) -> pd.DataFrame:
    """Parse Riot Data Dragon champion.json into a clean metadata DataFrame."""
    rows = []
    for champ_key, meta in champ_json["data"].items():
        info = meta.get("info", {})
        tags = meta.get("tags", [])
        attack = int(info.get("attack", 0))
        magic = int(info.get("magic", 0))
        defense = int(info.get("defense", 0))
        difficulty = int(info.get("difficulty", 0))

        if magic >= attack + 2:
            damage_type = "AP"
        elif attack >= magic + 2:
            damage_type = "AD"
        else:
            damage_type = "Hybrid"

        rows.append(
            {
                "champion_id": int(meta["key"]),
                "champion_name_ddragon": meta["name"],
                "champion_key": champ_key,
                "primary_class": tags[0] if len(tags) > 0 else "Unknown",
                "secondary_class": tags[1] if len(tags) > 1 else "None",
                "all_classes": "|".join(tags),
                "difficulty": difficulty,
                "attack": attack,
                "magic": magic,
                "defense": defense,
                "damage_type": damage_type,
            }
        )

    return pd.DataFrame(rows).sort_values("champion_id").reset_index(drop=True)


def build_items_df(item_json: dict) -> pd.DataFrame:
    """Parse Riot Data Dragon item.json into a deduplicated Summoner's Rift item table."""
    rows = []
    for item_id_str, meta in item_json["data"].items():
        maps = meta.get("maps", {})
        in_sr = bool(maps.get("11", True))
        name = meta.get("name", "").strip()
        if not name:
            continue

        gold = meta.get("gold", {})
        gold_total = int(gold.get("total", 0))
        purchasable = bool(gold.get("purchasable", False))
        tags = meta.get("tags", [])
        into_list = meta.get("into", [])

        is_t3_boots = name in T3_BOOTS_NAMES
        is_boots = ("Boots" in tags) or is_t3_boots or ("Shoes" in name) or ("Greaves" in name) or ("Treads" in name) or ("Steelcaps" in name)
        is_defensive_boots = name in DEFENSIVE_BOOTS_NAMES
        is_completed = (len(into_list) == 0 and gold_total >= 1500) or is_t3_boots

        rows.append(
            {
                "item_id": int(item_id_str),
                "item_name": name,
                "in_sr": in_sr,
                "purchasable": purchasable,
                "gold_total": gold_total,
                "is_completed": is_completed,
                "is_boots": is_boots,
                "is_t3_boots": is_t3_boots,
                "is_defensive_boots": is_defensive_boots,
                "tags": "|".join(tags),
            }
        )

    df_items = pd.DataFrame(rows)
    # Prioritize Summoner's Rift + purchasable + lowest item_id when names repeat across modes
    df_items = (
        df_items.sort_values(
            ["item_name", "in_sr", "purchasable", "item_id"],
            ascending=[True, False, False, True],
        )
        .drop_duplicates(subset=["item_name"], keep="first")
        .drop(columns=["in_sr", "purchasable"])
        .reset_index(drop=True)
    )
    return df_items


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "src" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    champ_json = fetch_json(CHAMP_URL)
    item_json = fetch_json(ITEM_URL)

    df_champs = build_champions_df(champ_json)
    df_items = build_items_df(item_json)

    champ_out = out_dir / "ddragon_champions.csv"
    item_out = out_dir / "ddragon_items.csv"
    df_champs.to_csv(champ_out, index=False, encoding="utf-8")
    df_items.to_csv(item_out, index=False, encoding="utf-8")

    print(f"Saved {len(df_champs)} champions to {champ_out}")
    print(f"Saved {len(df_items)} unique items to {item_out}")

    # Verify against raw dataset if present
    raw_csv = project_root / "data" / "raw" / "League of Legends Ranked Match Data  Season 15 (EUN).csv"
    if raw_csv.is_file():
        df_raw = pd.read_csv(raw_csv, usecols=["champion_id", "champion_name", "item0", "item1", "item2", "item3", "item4", "item5"])
        raw_ids = set(df_raw["champion_id"].unique())
        dd_ids = set(df_champs["champion_id"].unique())
        unmatched_champs = raw_ids - dd_ids
        print(f"Champion ID verification: {len(raw_ids & dd_ids)}/{len(raw_ids)} matched | unmatched: {len(unmatched_champs)}")

        raw_items = set(pd.concat([df_raw[f"item{i}"] for i in range(6)]).unique()) - {"Item_0"}
        dd_items = set(df_items["item_name"].unique())
        unmatched_items = raw_items - dd_items
        print(f"Item name verification: {len(raw_items & dd_items)}/{len(raw_items)} matched | unmatched: {sorted(unmatched_items)}")


if __name__ == "__main__":
    main()
