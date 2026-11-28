"""
Tiện ích dùng cho Q5 (phân bổ vàng) và Q6 (đội hình AD/AP & chiến lược vật phẩm).

Người phụ trách: Phát. Notebook sử dụng: notebooks/02c_analysis_phat.ipynb

Module gồm 4 nhóm hàm:
    1. Tiền xử lý chung (có ghi log số dòng sau mỗi bước).
    2. Ghép dữ liệu ngoài Riot Data Dragon (D1).
    3. Dựng bảng cấp đội–trận và ghép cặp đối thủ (D2).
    4. Thống kê: Gini, Wilson CI, cluster bootstrap, Cochran–Armitage, epsilon².
    5. Phong cách biểu đồ thống nhất.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Hằng số
# ---------------------------------------------------------------------------
TIER_ORDER = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM",
              "EMERALD", "DIAMOND", "MASTER", "GRANDMASTER", "CHALLENGER"]
TIER_NUM = {t: i for i, t in enumerate(TIER_ORDER)}
POSITIONS = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "SUPPORT"]
CONSTANT_COLS = ["queue", "map_id", "game_mode", "final_abilityHaste"]
ITEM_COLS = [f"item{i}" for i in range(6)]          # 6 ô trang bị chính
TRINKET_COL = "item6"                                # ô phụ kiện (mắt)
SHORT_MATCH_SEC = 15 * 60                            # ngưỡng trận cực ngắn
DDRAGON_URL = "https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/{kind}.json"


# ---------------------------------------------------------------------------
# 1. Tiền xử lý chung
# ---------------------------------------------------------------------------
class RowLog:
    """Ghi lại số dòng / số trận sau mỗi bước biến đổi dữ liệu."""

    def __init__(self):
        self.records = []

    def add(self, step: str, df: pd.DataFrame, note: str = ""):
        n_games = df["game_id"].nunique() if "game_id" in df.columns else np.nan
        prev = self.records[-1]["Số dòng"] if self.records else len(df)
        self.records.append({
            "Bước": step,
            "Số dòng": len(df),
            "Thay đổi": len(df) - prev,
            "Số cột": df.shape[1],
            "Số trận": n_games,
            "Ghi chú": note,
        })

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Đọc file CSV gốc (68,300 dòng × 69 cột)."""
    return pd.read_csv(path)


def _fix_invalid_positions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gán lại nhãn `Invalid` bằng vị trí còn thiếu trong đội (đồng đội đủ 4 vị trí còn lại)."""
    df = df.copy()
    fixes = []
    for idx in df.index[df["position"] == "Invalid"]:
        g, t = df.at[idx, "game_id"], df.at[idx, "team"]
        present = set(df.loc[(df["game_id"] == g) & (df["team"] == t), "position"])
        missing = [p for p in POSITIONS if p not in present]
        new_pos = missing[0] if len(missing) == 1 else np.nan
        fixes.append({"game_id": g, "champion_name": df.at[idx, "champion_name"],
                      "vị trí cũ": "Invalid", "vị trí mới": new_pos})
        df.at[idx, "position"] = new_pos
    return df, pd.DataFrame(fixes)


def clean_common(raw: pd.DataFrame, drop_short: bool = True) -> tuple[pd.DataFrame, RowLog, dict]:
    """Quy trình làm sạch dùng chung cho Q5–Q6.

    Trả về (df_sạch, nhật ký số dòng, dict thông tin phụ để báo cáo).
    Các dòng *không* bị xóa ngoại trừ bước lọc trận < 15 phút (tùy chọn `drop_short`);
    các bất thường khác chỉ được gắn cờ để kiểm tra độ vững (D6).
    """
    log = RowLog()
    info = {}
    df = raw.copy()
    log.add("0. Dữ liệu gốc", df, "1 dòng = 1 người chơi trong 1 trận")

    # B1: bỏ cột hằng số
    const = [c for c in CONSTANT_COLS if df[c].nunique(dropna=False) == 1]
    df = df.drop(columns=const)
    info["constant_cols"] = const
    log.add("1. Bỏ cột hằng số", df, ", ".join(const))

    # B2: cột phái sinh cơ bản
    df["team"] = np.where(df["participant_id"] <= 5, "BLUE", "RED")
    df["dur_min"] = df["duration"] / 60
    df["tier_num"] = df["solo_tier"].map(TIER_NUM)
    df["match_tier"] = df.groupby("game_id")["tier_num"].transform("mean")
    df["patch"] = df["game_version"].str.split(".").str[:2].str.join(".")
    log.add("2. Thêm cột team, dur_min, tier_num, match_tier, patch", df, "không đổi số dòng")

    # B3: sửa 3 nhãn Invalid
    df, fixes = _fix_invalid_positions(df)
    info["invalid_fixes"] = fixes
    log.add("3. Sửa nhãn position = Invalid", df, f"{len(fixes)} dòng được gán lại")

    # B4: Item_0 là ô trống -> NaN
    item_all = ITEM_COLS + [TRINKET_COL]
    n_empty = int((df[item_all] == "Item_0").sum().sum())
    n_empty_trinket = int((df[TRINKET_COL] == "Item_0").sum())
    df[item_all] = df[item_all].replace("Item_0", np.nan)
    info["n_item0"] = n_empty
    info["n_item0_trinket"] = n_empty_trinket
    log.add("4. Item_0 → NaN (ô trống)", df, f"{n_empty:,} ô trống, trong đó {n_empty_trinket} ở item6")

    # B5: gắn cờ bất thường (không xóa)
    df["is_short"] = df["duration"] < SHORT_MATCH_SEC
    df["gold_anomaly"] = df["gold_spent"] > 2 * df["gold_earned"]
    df["match_gold_anomaly"] = df.groupby("game_id")["gold_anomaly"].transform("any")
    team_ok = (df.groupby(["game_id", "team"])["position"]
                 .apply(lambda s: sorted(s.dropna()) == sorted(POSITIONS))
                 .rename("lane_ok").reset_index())
    df = df.merge(team_ok, on=["game_id", "team"], how="left")
    df["lane_conflict"] = ~df["lane_ok"]
    df["match_lane_conflict"] = df.groupby("game_id")["lane_conflict"].transform("any")
    df["is_euw"] = df["platform_id"] == "EUW1"
    info["n_short_games"] = int(df.loc[df["is_short"], "game_id"].nunique())
    info["n_gold_anomaly_rows"] = int(df["gold_anomaly"].sum())
    info["n_lane_conflict_teams"] = int((~team_ok["lane_ok"]).sum())
    info["n_euw_games"] = int(df.loc[df["is_euw"], "game_id"].nunique())
    log.add("5. Gắn cờ bất thường", df,
            f"{info['n_short_games']} trận <15p, {info['n_gold_anomaly_rows']} dòng gold_spent>2×earned, "
            f"{info['n_lane_conflict_teams']} đội tranh lane, {info['n_euw_games']} trận EUW1")

    # B6: bỏ trận < 15 phút (đầu hàng sớm / remake) cho phân tích chính
    if drop_short:
        df = df[~df["is_short"]].reset_index(drop=True)
        log.add("6. Bỏ trận < 15 phút", df, f"-{info['n_short_games']} trận (kiểm tra lại ở D6)")
    return df, log, info


# ---------------------------------------------------------------------------
# 2. Riot Data Dragon (D1)
# ---------------------------------------------------------------------------
def load_ddragon(kind: str, version: str, cache_dir: str | Path) -> dict:
    """Đọc champion/item JSON từ thư mục cache; nếu chưa có thì tải từ CDN chính thức của Riot."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{kind}_{version}.json"
    if not path.exists():
        url = DDRAGON_URL.format(version=version, kind=kind)
        with urllib.request.urlopen(url, timeout=60) as resp:
            path.write_bytes(resp.read())
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def champion_table(champ_json: dict) -> pd.DataFrame:
    """Bảng tướng từ Data Dragon + nhãn loại sát thương chủ đạo (AP/AD).

    Quy tắc: tướng là AP nếu `info.magic > info.attack`. Khi hai chỉ số bằng nhau
    (7 tướng, gồm vài tướng mới có info = 0/0) thì dùng tag chính: Mage/Support/Tank → AP.
    """
    rows = []
    for v in champ_json["data"].values():
        rows.append({
            "champion_id": int(v["key"]),
            "dd_name": v["name"],
            "tags": "|".join(v["tags"]),
            "primary_tag": v["tags"][0],
            "info_attack": v["info"]["attack"],
            "info_magic": v["info"]["magic"],
            "difficulty": v["info"]["difficulty"],
        })
    ch = pd.DataFrame(rows)
    tie = ch["info_attack"] == ch["info_magic"]
    ch["dd_ap"] = (ch["info_magic"] > ch["info_attack"]) | (tie & ch["primary_tag"].isin(["Mage", "Support", "Tank"]))
    ch["dd_tie_rule"] = tie
    return ch


def item_table(item_json: dict) -> pd.DataFrame:
    rows = []
    for k, v in item_json["data"].items():
        rows.append({
            "item_id": k, "item_name": v["name"], "tags": "|".join(v.get("tags", [])),
            "gold_total": v["gold"]["total"], "gold_base": v["gold"]["base"],
            "purchasable": v["gold"].get("purchasable", False),
            "on_sr": bool(v.get("maps", {}).get("11", False)),
            "from": "|".join(v.get("from", [])),
        })
    return pd.DataFrame(rows)


def tier3_boot_names(item_json: dict) -> set[str]:
    """Suy ra danh sách Giày Bậc 3 (Season 15) từ cây nâng cấp trong Data Dragon.

    Giày Bậc 3 = vật phẩm trên Summoner's Rift, mua được, nâng cấp trực tiếp từ một
    đôi giày bậc 2 (con của `Boots` 1001, hoặc Synchronized Souls 3013) với phí nâng cấp 750 vàng.
    """
    data = item_json["data"]
    boots_family = {"1001", *data["1001"].get("into", []), "3013"}
    tier2 = boots_family - {"1001"}
    names = set()
    for v in data.values():
        if (v.get("maps", {}).get("11") and v["gold"].get("purchasable")
                and v["gold"]["base"] == 750 and v.get("from")
                and set(v["from"]) <= tier2):
            names.add(v["name"])
    return names


# ---------------------------------------------------------------------------
# 3. Đặc trưng cấp người chơi & bảng cấp đội–trận (D2)
# ---------------------------------------------------------------------------
ARMOR_BOOTS = {"Plated Steelcaps", "Armored Advance"}          # giày giáp bậc 2 / bậc 3
MR_BOOTS = {"Mercury's Treads", "Chainlaced Crushers"}          # giày kháng phép bậc 2 / bậc 3
SWITCHED_TRINKETS = {"Oracle Lens", "Farsight Alteration"}      # phụ kiện đã đổi
DEFAULT_TRINKET = "Stealth Ward"                                # phụ kiện mặc định


def add_player_features(df: pd.DataFrame, champ_tbl: pd.DataFrame, t3_names: set[str]) -> pd.DataFrame:
    """Gắn các đặc trưng cấp người chơi dùng cho Q5–Q6 (không đổi số dòng)."""
    n0 = len(df)
    out = df.merge(champ_tbl[["champion_id", "dd_ap", "primary_tag"]], on="champion_id",
                   how="left", validate="many_to_one")
    assert len(out) == n0, "merge làm thay đổi số dòng"
    items = out[ITEM_COLS]
    out["build_ap"] = out["final_abilityPower"] > out["final_attackDamage"]
    out["has_t3"] = items.isin(t3_names).any(axis=1)
    out["armor_boots"] = items.isin(ARMOR_BOOTS).any(axis=1)
    out["mr_boots"] = items.isin(MR_BOOTS).any(axis=1)
    out["trinket_eligible"] = out[TRINKET_COL].isin(SWITCHED_TRINKETS | {DEFAULT_TRINKET})
    out["switched_trinket"] = out[TRINKET_COL].isin(SWITCHED_TRINKETS)
    out["team_gold"] = out.groupby(["game_id", "team"])["gold_earned"].transform("sum")
    out["gold_share"] = out["gold_earned"] / out["team_gold"]
    return out


def build_team_table(players: pd.DataFrame) -> pd.DataFrame:
    """Gom 5 người chơi → 1 dòng đội–trận, rồi ghép cột của đội đối thủ.

    Yêu cầu các cột từ `clean_common` và `add_player_features`.
    """
    g = players.groupby(["game_id", "team"], sort=True)
    team = g.agg(
        win=("win", "first"), duration=("duration", "first"), dur_min=("dur_min", "first"),
        match_tier=("match_tier", "first"), patch=("patch", "first"), is_euw=("is_euw", "first"),
        is_short=("is_short", "first"), match_gold_anomaly=("match_gold_anomaly", "first"),
        lane_conflict=("lane_conflict", "first"), match_lane_conflict=("match_lane_conflict", "first"),
        team_gold=("gold_earned", "sum"), team_dmg=("damage_to_champ", "sum"),
        n_ap=("dd_ap", "sum"), n_ap_build=("build_ap", "sum"),
        n_t3=("has_t3", "sum"), n_armor_boots=("armor_boots", "sum"), n_mr_boots=("mr_boots", "sum"),
        n_players=("participant_id", "size"),
    ).reset_index()
    team["gold_gini"] = g["gold_earned"].apply(gini).to_numpy()
    team["top2_share"] = g["gold_earned"].apply(lambda s: np.sort(s.to_numpy())[-2:].sum() / s.sum()).to_numpy()
    team["any_t3"] = team["n_t3"] > 0
    team["blue"] = (team["team"] == "BLUE").astype(int)
    team["win_i"] = team["win"].astype(int)
    team = add_opponent(team, ["team_gold", "gold_gini", "top2_share", "n_ap", "n_ap_build",
                               "any_t3", "n_armor_boots", "n_mr_boots"])
    team["gold_diff"] = team["team_gold"] - team["opp_team_gold"]
    team["gold_lead_pct"] = 100 * team["gold_diff"] / (team["team_gold"] + team["opp_team_gold"])
    team["dmg_per_gold"] = team["team_dmg"] / team["team_gold"]
    team["tier_group"] = tier_group(team["match_tier"])
    return team


def gini(x) -> float:
    """Hệ số Gini của một vector không âm (0 = chia đều tuyệt đối)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    idx = np.arange(1, n + 1)
    return float(((2 * idx - n - 1) @ x) / (n * x.sum()))


def add_opponent(team_df: pd.DataFrame, cols: list[str], prefix: str = "opp_") -> pd.DataFrame:
    """Ghép các cột của đội đối thủ (cùng game_id, khác team) vào từng dòng đội–trận."""
    opp = team_df[["game_id", "team", *cols]].copy()
    opp["team"] = opp["team"].map({"BLUE": "RED", "RED": "BLUE"})
    opp = opp.rename(columns={c: prefix + c for c in cols})
    out = team_df.merge(opp, on=["game_id", "team"], how="left", validate="one_to_one")
    return out


def tier_group(match_tier: pd.Series) -> pd.Series:
    """Nhóm bậc rank trung bình của trận thành 5 nhóm đủ cỡ mẫu."""
    return pd.cut(match_tier, [-1, 3.5, 4.5, 5.5, 6.5, 10],
                  labels=["≤ Gold", "Platinum", "Emerald", "Diamond", "Master+"])


# ---------------------------------------------------------------------------
# 4. Thống kê
# ---------------------------------------------------------------------------
def wilson_ci(k, n, alpha: float = 0.05):
    """Khoảng tin cậy Wilson cho tỷ lệ k/n (vector hóa)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    z = stats.norm.ppf(1 - alpha / 2)
    p = np.divide(k, n, out=np.full_like(k, np.nan), where=n > 0)
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def rate_table(df: pd.DataFrame, by, value: str) -> pd.DataFrame:
    """Tỷ lệ (mean của biến 0/1) theo nhóm + Wilson 95% CI."""
    g = df.groupby(by, observed=True)[value].agg(n="size", k="sum").reset_index()
    g["rate"] = g["k"] / g["n"]
    g["ci_low"], g["ci_high"] = wilson_ci(g["k"], g["n"])
    return g


def cluster_bootstrap_mean(df: pd.DataFrame, group: str, value: str, cluster: str = "game_id",
                           B: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Trung bình theo nhóm + CI 95% bằng bootstrap theo cụm (percentile).

    Mỗi lần bootstrap lấy mẫu lại *cả trận đấu* (có hoàn lại), giữ nguyên 2 đội của một trận.
    Dùng khi đơn vị là đội–trận: 2 đội cùng trận phụ thuộc nhau (một thắng một thua),
    nên bootstrap từng dòng độc lập sẽ cho CI hẹp giả tạo.
    Cài đặt vectơ hóa: trọng số mỗi cụm = số lần cụm được chọn.
    """
    rng = np.random.default_rng(seed)
    d = df[[cluster, group, value]].dropna(subset=[value])
    cl = pd.Categorical(d[cluster])
    gr = pd.Categorical(d[group])
    n_cl, n_gr = len(cl.categories), len(gr.categories)
    S = np.zeros((n_cl, n_gr))
    N = np.zeros((n_cl, n_gr))
    np.add.at(S, (cl.codes, gr.codes), d[value].to_numpy(dtype=float))
    np.add.at(N, (cl.codes, gr.codes), 1.0)
    W = rng.multinomial(n_cl, np.full(n_cl, 1 / n_cl), size=B)   # B × n_cl
    boot = (W @ S) / (W @ N)
    cats = pd.Categorical(gr.categories, categories=gr.categories, ordered=True)
    return pd.DataFrame({
        group: cats, "n": N.sum(0).astype(int), "estimate": S.sum(0) / N.sum(0),
        "ci_low": np.nanpercentile(boot, 2.5, axis=0),
        "ci_high": np.nanpercentile(boot, 97.5, axis=0),
    })


def cochran_armitage(successes, totals, scores=None):
    """Kiểm định xu hướng Cochran–Armitage (hai phía) cho tỷ lệ theo nhóm có thứ tự."""
    k = np.asarray(successes, dtype=float)
    n = np.asarray(totals, dtype=float)
    s = np.arange(len(k), dtype=float) if scores is None else np.asarray(scores, dtype=float)
    N, K = n.sum(), k.sum()
    p = K / N
    t = np.sum(s * (k - n * p))
    var = p * (1 - p) * (np.sum(n * s ** 2) - np.sum(n * s) ** 2 / N)
    z = t / np.sqrt(var)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def epsilon_squared(H: float, n: int, k: int) -> float:
    """Cỡ hiệu ứng ε² cho Kruskal–Wallis: (H − k + 1) / (n − k)."""
    return (H - k + 1) / (n - k)


def or_table(result, names: dict | None = None) -> pd.DataFrame:
    """Bảng Odds Ratio + 95% CI + p-value từ một mô hình logit của statsmodels."""
    ci = result.conf_int()
    out = pd.DataFrame({
        "OR": np.exp(result.params),
        "CI 2.5%": np.exp(ci.iloc[:, 0]),
        "CI 97.5%": np.exp(ci.iloc[:, 1]),
        "p-value": result.pvalues,
    })
    if names:
        out = out.rename(index=names)
    return out


# ---------------------------------------------------------------------------
# 5. Biểu đồ
# ---------------------------------------------------------------------------
COLORS = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
    "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948",
    "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb",
}
SERIES = [COLORS[c] for c in ["blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red"]]
POSITION_COLORS = dict(zip(POSITIONS, SERIES[:5]))


def set_plot_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": COLORS["surface"], "axes.facecolor": COLORS["surface"],
        "savefig.facecolor": COLORS["surface"], "figure.dpi": 110, "savefig.dpi": 160,
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.labelcolor": COLORS["ink2"],
        "axes.edgecolor": COLORS["axis"], "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": COLORS["grid"], "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": COLORS["muted"], "ytick.color": COLORS["muted"],
        "xtick.labelcolor": COLORS["ink2"], "ytick.labelcolor": COLORS["ink2"],
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2, "lines.markersize": 6,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def save_fig(fig, name: str, fig_dir: str | Path):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png", bbox_inches="tight")
