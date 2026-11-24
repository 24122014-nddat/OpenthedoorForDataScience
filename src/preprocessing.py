"""Shared preprocessing, cleaning, Data Dragon merging, and match aggregation utilities.

All cleaning rules synthesize findings from team EDA notebooks (`01_numeric_exploration.ipynb`
and `01_non_numeric_exploration.ipynb`) so every downstream analysis uses identical row counts
and verified domain rules.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


RAW_FILENAME = "League of Legends Ranked Match Data  Season 15 (EUN).csv"
VALID_ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "SUPPORT"]
RANK_ORDER = [
    "IRON",
    "BRONZE",
    "SILVER",
    "GOLD",
    "PLATINUM",
    "EMERALD",
    "DIAMOND",
    "MASTER",
    "GRANDMASTER",
    "CHALLENGER",
]
TIER_TO_NUM = {tier: idx + 1 for idx, tier in enumerate(RANK_ORDER)}
CONSTANT_COLS = ["queue", "map_id", "game_mode", "final_abilityHaste"]
ITEM_SLOTS = [f"item{i}" for i in range(6)]
ALL_ITEM_COLS = [f"item{i}" for i in range(7)]


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_raw_data_path(filename: str = RAW_FILENAME) -> Path:
    """Locate the raw match CSV across standard project working directories."""
    root = _project_root()
    candidates = [
        root / "data" / "raw" / filename,
        Path.cwd() / "data" / "raw" / filename,
        Path.cwd().parent / "data" / "raw" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Could not locate raw dataset '{filename}' under data/raw/.")


def load_raw_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load raw Season 15 EUN ranked match CSV without mutating on-disk data."""
    csv_path = path if path is not None else find_raw_data_path()
    return pd.read_csv(csv_path)


def _map_rank_group(tier: object) -> str:
    """Group 10 ranked tiers into 3 well-powered strata for subgroup analysis."""
    if pd.isna(tier) or tier == "UNRANKED":
        return "Unranked"
    if tier in {"IRON", "BRONZE", "SILVER", "GOLD"}:
        return "Iron-Gold"
    if tier in {"PLATINUM", "EMERALD"}:
        return "Platinum-Emerald"
    return "Diamond+"


def clean_player_data(
    df_raw: pd.DataFrame,
    drop_short_games: bool = False,
    min_duration_sec: int = 900,
    verbose: bool = True,
) -> pd.DataFrame:
    """Apply standardized team cleaning rules at the player-match level.

    Rules applied:
      1. Parse `start_utc` to UTC datetime, extract `patch_minor`, `duration_min`, `side`.
      2. Drop zero-variance constant columns (`queue`, `map_id`, `game_mode`, `final_abilityHaste`).
      3. Fix the 3 known `position == 'Invalid'` records verified via teammate roles
         (Yuumi/Lulu -> SUPPORT, Volibear -> TOP).
      4. Flag `is_short_game` (duration < 900s) and `is_non_standard_comp` (teams lacking 5 distinct roles).
      5. Replace Viego placeholder `final_power == 10000` -> NaN, `gold_spent > 2*gold_earned` -> NaN,
         and `Item_0` -> NaN while recording `n_items_filled`.
      6. Encode ordered `solo_tier`, numeric `solo_tier_num`, and 3-level `rank_group`.
      7. Optionally drop whole matches with duration < `min_duration_sec` to preserve 10 rows/game.
    """
    df = df_raw.copy()
    n_start = len(df)
    g_start = df["game_id"].nunique()

    # 1. Temporal & side metadata
    df["start_utc"] = pd.to_datetime(df["start_utc"], utc=True)
    df["patch_minor"] = df["game_version"].astype(str).str.split(".").str[:2].str.join(".")
    df["duration_min"] = df["duration"] / 60.0
    df["side"] = np.where(df["participant_id"] <= 5, "Blue", "Red")

    # 2. Drop constant columns
    cols_to_drop = [c for c in CONSTANT_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # 3. Fix 3 verified Invalid position labels
    invalid_mask = df["position"] == "Invalid"
    if invalid_mask.any():
        df.loc[invalid_mask & df["champion_name"].isin(["Yuumi", "Lulu"]), "position"] = "SUPPORT"
        df.loc[invalid_mask & (df["champion_name"] == "Volibear"), "position"] = "TOP"

    # 4. Flags for short matches & non-standard team roles ("tranh lane")
    df["is_short_game"] = df["duration"] < min_duration_sec
    role_nunique = df.groupby(["game_id", "side"])["position"].transform("nunique")
    df["is_non_standard_comp"] = role_nunique < 5

    # 5. Clean verified anomalies & placeholders
    for pcol in ["final_power", "final_powerMax"]:
        if pcol in df.columns:
            df.loc[df[pcol] == 10000, pcol] = np.nan

    anom_gold = df["gold_spent"] > 2 * df["gold_earned"]
    df.loc[anom_gold, "gold_spent"] = np.nan

    df["n_items_filled"] = (df[ITEM_SLOTS] != "Item_0").sum(axis=1)
    for icol in ALL_ITEM_COLS:
        df[icol] = df[icol].replace("Item_0", np.nan)

    # 6. Rank ordering & grouping
    df["solo_tier_clean"] = df["solo_tier"].fillna("UNRANKED")
    tier_dtype = pd.CategoricalDtype(categories=RANK_ORDER + ["UNRANKED"], ordered=True)
    df["solo_tier_cat"] = df["solo_tier_clean"].astype(tier_dtype)
    df["solo_tier_num"] = df["solo_tier"].map(TIER_TO_NUM)
    df["rank_group"] = df["solo_tier_clean"].map(_map_rank_group)

    # 7. Optional whole-match filtering for < 15 min games
    if drop_short_games:
        df = df[~df["is_short_game"]].copy().reset_index(drop=True)

    if verbose:
        n_end = len(df)
        g_end = df["game_id"].nunique()
        print(
            f"[clean_player_data] Rows: {n_start:,} -> {n_end:,} ({n_end - n_start:+,}) | "
            f"Matches: {g_start:,} -> {g_end:,} ({g_end - g_start:+,}) | "
            f"Dropped cols: {cols_to_drop}"
        )
    return df


def merge_champion_metadata(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Merge Riot Data Dragon champion metadata onto player-match rows (D1 Combining data)."""
    dd_path = _project_root() / "src" / "data" / "ddragon_champions.csv"
    dd_champs = pd.read_csv(dd_path)

    n_before = len(df)
    merged = df.merge(
        dd_champs[["champion_id", "primary_class", "secondary_class", "difficulty", "damage_type"]],
        on="champion_id",
        how="left",
    )
    unmatched = int(merged["primary_class"].isna().sum())
    if verbose:
        print(
            f"[merge_champion_metadata] Rows before: {n_before:,} -> after: {len(merged):,} | "
            f"Unmatched champion_id rows: {unmatched}"
        )
    return merged


def build_team_match_table(df_players: pd.DataFrame) -> pd.DataFrame:
    """Aggregate player rows (10/game) to team-match rows (2/game = 13,660 on full data)."""
    team_df = (
        df_players.groupby(["game_id", "side"], as_index=False)
        .agg(
            start_utc=("start_utc", "first"),
            patch_minor=("patch_minor", "first"),
            duration=("duration", "first"),
            duration_min=("duration_min", "first"),
            win=("win", "first"),
            is_short_game=("is_short_game", "first"),
            is_non_standard_comp=("is_non_standard_comp", "first"),
            team_baronKills=("team_baronKills", "first"),
            team_dragonKills=("team_dragonKills", "first"),
            team_towerKills=("team_towerKills", "first"),
            team_champKills=("team_champKills", "first"),
            team_riftHeraldKills=("team_riftHeraldKills", "first"),
            team_inhibitorKills=("team_inhibitorKills", "first"),
            team_gold_earned=("gold_earned", "sum"),
            team_damage_to_champ=("damage_to_champ", "sum"),
            team_vision_score=("vision_score", "sum"),
            team_avg_tier_num=("solo_tier_num", "mean"),
        )
    )
    team_df["match_rank_group"] = np.where(
        team_df["team_avg_tier_num"] >= 6.0,
        "Emerald+",
        "Iron-Platinum",
    )
    return team_df


def build_paired_match_table(team_df: pd.DataFrame) -> pd.DataFrame:
    """Reshape team-match table (2 rows/game) into paired Blue vs Red match table (1 row/game)."""
    blue = team_df[team_df["side"] == "Blue"].set_index("game_id")
    red = team_df[team_df["side"] == "Red"].set_index("game_id")

    paired = pd.DataFrame(index=blue.index)
    paired["start_utc"] = blue["start_utc"]
    paired["patch_minor"] = blue["patch_minor"]
    paired["duration"] = blue["duration"]
    paired["duration_min"] = blue["duration_min"]
    paired["blue_win"] = blue["win"].astype(int)
    paired["is_short_game"] = blue["is_short_game"]
    paired["any_non_standard_comp"] = blue["is_non_standard_comp"] | red["is_non_standard_comp"]

    for col in [
        "team_baronKills",
        "team_dragonKills",
        "team_towerKills",
        "team_riftHeraldKills",
        "team_inhibitorKills",
        "team_champKills",
        "team_gold_earned",
        "team_damage_to_champ",
        "team_vision_score",
    ]:
        short_name = col.replace("team_", "").replace("Kills", "")
        paired[f"blue_{short_name}"] = blue[col]
        paired[f"red_{short_name}"] = red[col]
        paired[f"delta_{short_name}"] = blue[col] - red[col]

    paired["match_avg_tier_num"] = (blue["team_avg_tier_num"] + red["team_avg_tier_num"]) / 2.0
    paired["match_rank_group"] = np.where(
        paired["match_avg_tier_num"] >= 6.0,
        "Emerald+",
        "Iron-Platinum",
    )
    paired["duration_bucket"] = pd.cut(
        paired["duration_min"],
        bins=[0, 25, 35, 120],
        labels=["Early (<25m)", "Mid (25-35m)", "Late (>35m)"],
        right=False,
    )
    return paired.reset_index()


def compute_mvp_scores(df_players: pd.DataFrame) -> pd.DataFrame:
    """Compute 3 MVP scoring variants within winning teams (1 MVP per winning team).

    Variants:
      - `ps_raw`: Damage & Kill-focused composite score (OP.GG style).
      - `ps_balanced`: Reweighted score increasing vision_share and damage_taken_share.
      - `ps_role_norm`: Role-normalized Z-score composite comparing players against same-role peers.
    """
    winners = df_players[df_players["win"] == True].copy()

    # Within-team shares
    for raw_col, share_col in [
        ("damage_to_champ", "damage_share"),
        ("gold_earned", "gold_share"),
        ("vision_score", "vision_share"),
        ("damage_taken", "damage_taken_share"),
    ]:
        team_sum = winners.groupby("game_id")[raw_col].transform("sum")
        winners[share_col] = (winners[raw_col] / team_sum.replace(0, np.nan)).fillna(0.0)

    max_kda = winners.groupby("game_id")["kda_ratio"].transform("max")
    winners["kda_team_norm"] = (winners["kda_ratio"] / max_kda.replace(0, np.nan)).fillna(0.0)

    # 1. Raw damage & gold-centric MVP score (classic carry-biased OP.GG style)
    winners["ps_raw"] = (
        0.45 * winners["damage_share"]
        + 0.25 * winners["kill_participation"]
        + 0.20 * winners["kda_team_norm"]
        + 0.10 * winners["gold_share"]
    )

    # 2. Balanced MVP score (more credit to vision & frontline soaking)
    winners["ps_balanced"] = (
        0.25 * winners["damage_share"]
        + 0.25 * winners["kill_participation"]
        + 0.15 * winners["kda_team_norm"]
        + 0.20 * winners["vision_share"]
        + 0.15 * winners["damage_taken_share"]
    )

    # 3. Role-normalized Z-score MVP
    z_cols = ["damage_share", "kill_participation", "kda_ratio", "vision_share", "damage_taken_share"]
    for col in z_cols:
        grp_mean = winners.groupby("position")[col].transform("mean")
        grp_std = winners.groupby("position")[col].transform("std").replace(0, 1.0)
        winners[f"z_{col}"] = (winners[col] - grp_mean) / grp_std

    winners["ps_role_norm"] = (
        0.25 * winners["z_damage_share"]
        + 0.25 * winners["z_kill_participation"]
        + 0.20 * winners["z_kda_ratio"]
        + 0.20 * winners["z_vision_share"]
        + 0.10 * winners["z_damage_taken_share"]
    )

    # Deterministic tie-breaking via (score, participant_id)
    for score_col, flag_col in [
        ("ps_raw", "is_mvp_raw"),
        ("ps_balanced", "is_mvp_balanced"),
        ("ps_role_norm", "is_mvp_role_norm"),
    ]:
        winners[flag_col] = winners.groupby("game_id")[score_col].rank(method="first", ascending=False) == 1

    return winners
