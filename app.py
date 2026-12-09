from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(
    page_title="Flyway Pune",
    page_icon="🪶",
    layout="wide",
)

PARQUET_PATH = Path("data/processed/pune_ebd_2021_2025.parquet")
CSV_PATH = Path("data/processed/pune_ebd_2021_2025.csv")
PARQUET_URL = (
    "https://huggingface.co/datasets/Drew612/flyway-pune-data/resolve/main/pune_ebd_2021_2025.parquet"
)
INAT_OBS_ENDPOINT = "https://api.inaturalist.org/v1/observations"

MONTH_LABELS: dict[int, str] = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}
MONTH_ORDER: list[str] = [MONTH_LABELS[m] for m in range(1, 13)]

SEASON_WINDOWS: dict[str, list[int]] = {
    "Winter Corridor (Nov–Mar)": [11, 12, 1, 2, 3],
    "Pre-Monsoon / Summer (Apr–Jun)": [4, 5, 6],
    "Monsoon Movement (Jul–Sep)": [7, 8, 9],
    "Post-Monsoon Passage (Oct)": [10],
}

RARITY_TIERS: list[tuple[str, float]] = [
    ("Vagrant / Rare (<0.05%)", 0.05),
    ("Uncommon (0.05%–0.5%)", 0.5),
    ("Occasional (0.5%–3.0%)", 3.0),
    ("Common (≥3.0%)", float("inf")),
]


FLYWAY_CSS = """
<style>
    [data-testid="stFileUploaderDropzone"] {
        background-color: #ffffff !important;
        border: 1px dashed #1f5434 !important;
        color: #15291e !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #15291e !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #1f5434 !important;
        color: #ffffff !important;
    }.stApp {
        background-color: #f4f6f1;
        color: #15291e;
    }
    [data-testid="stSidebar"] {
        background-color: #e6ede2;
        border-right: 1px solid #c7d5c1;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #144227 !important;
    }
    [data-testid="stSidebar"] code {
        background-color: #d6e2d1 !important;
        color: #123522 !important;
        padding: 0.12rem 0.35rem;
        border-radius: 6px;
    }
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] span {
        color: #144227 !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
    }
    [data-baseweb="select"] > div {
        background-color: #1f5434 !important;
        color: #ffffff !important;
        border-color: #163e26 !important;
        border-radius: 10px !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
    }
    .stMultiSelect [data-baseweb="tag"],
    .stMultiSelect [data-baseweb="tag"] > span,
    .stMultiSelect [data-baseweb="tag"] span,
    .stMultiSelect [data-baseweb="tag"] div,
    .stMultiSelect [data-baseweb="tag"] svg,
    [data-baseweb="tag"],
    [data-baseweb="tag"] > span,
    [data-baseweb="tag"] span,
    [data-baseweb="tag"] div,
    [data-baseweb="tag"] svg {
        background-color: #19472b !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        fill: #ffffff !important;
        border-color: #10311d !important;
    }
    [data-baseweb="input"] > div,
    [data-baseweb="input"] input {
        background-color: #1f5434 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border-color: #163e26 !important;
        border-radius: 10px !important;
    }
    .stButton > button,
    .stButton > button * {
        background-color: #1f5434 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border-color: #163e26 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover {
        background-color: #163e26 !important;
        color: #ffffff !important;
    }
    .flyway-hero {
        background: #ffffff;
        border: 1px solid #cfdacc;
        border-radius: 16px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 1rem;
    }
    .flyway-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #144227;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .flyway-sub {
        color: #3f5549;
        font-size: 0.92rem;
        margin-top: 0.25rem;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.5rem 0 1.1rem 0;
    }
    .kpi-box {
        background: #1f5434;
        border: 1px solid #163e26;
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #d6eadc;
    }
    .kpi-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 0.15rem;
    }
    .flyway-card {
        background-color: #ffffff;
        border: 1px solid #d2ddd0;
        border-radius: 16px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
    }
    .flyway-pill {
        display: inline-block;
        background-color: #1f5434;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        margin-right: 0.4rem;
        margin-bottom: 0.35rem;
    }
    .flyway-pill-soft {
        display: inline-block;
        background-color: #eef2eb;
        color: #144227;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        margin-right: 0.4rem;
        margin-bottom: 0.35rem;
        border: 1px solid #c5d4c0;
    }
    .meta-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #1f5434;
        font-weight: 700;
    }
    .meta-value {
        font-size: 0.98rem;
        font-weight: 600;
        color: #15291e;
        margin-top: 0.12rem;
    }
    .species-heading {
        font-size: 1.25rem;
        font-weight: 700;
        color: #144227;
        margin: 0;
    }
    .species-sci {
        font-style: italic;
        color: #455c4f;
        font-size: 0.95rem;
        font-weight: 500;
    }
    [data-testid="stTabList"] {
        gap: 0.5rem;
        border-bottom: 1px solid #cfdacc;
    }
    button[data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 0.5rem 0.9rem !important;
    }
    button[data-baseweb="tab"] * {
        color: #3a5444 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] * {
        color: #144227 !important;
        font-weight: 700 !important;
    }
    [data-testid="stTabHighlight"],
    [data-baseweb="tab-highlight"] {
        background-color: #1f5434 !important;
    }
</style>
"""


@dataclass(frozen=True)
class SpeciesSummary:
    common_name: str
    scientific_name: str
    view_checklists: int
    district_checklists: int
    view_freq_pct: float
    district_freq_pct: float
    rarity_tier: str
    season_pattern: str
    peak_month: str
    active_months: str
    active_years: str
    top_hotspot: str
    mean_count: float | None
    max_count: int | None


@st.cache_data(show_spinner="Loading Flyway Pune records...")
def load_observations(uploaded_file=None) -> tuple[pd.DataFrame, bool]:
    if uploaded_file is not None:
        name = uploaded_file.name.lower()
        if name.endswith(".parquet"):
            return pd.read_parquet(uploaded_file), False
        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file, low_memory=False), False

    if PARQUET_PATH.exists():
        return pd.read_parquet(PARQUET_PATH), False
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH, low_memory=False), False
    if PARQUET_URL.strip():
        try:
            return pd.read_parquet(PARQUET_URL.strip()), False
        except Exception as exc:
            st.warning(f"Could not load dataset from URL ({exc}); showing sample preview.")

    sample = pd.DataFrame(
        {
            "SAMPLING EVENT IDENTIFIER": ["S1", "S1", "S2", "S2", "S3", "S4", "S5", "S6"],
            "COMMON NAME": [
                "Red-vented Bulbul",
                "Black Kite",
                "Purple Sunbird",
                "Common Myna",
                "Bar-headed Goose",
                "Ashy Prinia",
                "Amur Falcon",
                "Rose-ringed Parakeet",
            ],
            "SCIENTIFIC NAME": [
                "Pycnonotus cafer",
                "Milvus migrans",
                "Cinnyris asiaticus",
                "Acridotheres tristis",
                "Anser indicus",
                "Prinia socialis",
                "Falco amurensis",
                "Psittacula krameri",
            ],
            "LOCALITY": [
                "Vetal Tekdi (Near ARAI)",
                "Vetal Tekdi (Near ARAI)",
                "Fergusson College Campus",
                "Fergusson College Campus",
                "Ujani Dam--Kumbhargaon Bird Sanctuary",
                "Sinhagad Valley",
                "Pashan Lake",
                "NDA Road",
            ],
            "year": [2021, 2021, 2022, 2022, 2023, 2023, 2024, 2025],
            "month": [3, 3, 11, 11, 1, 8, 12, 2],
            "obs_count_num": [4, 2, 3, 5, 18, 3, 7, 6],
            "is_complete": [True, True, True, True, True, False, True, True],
            "APPROVED": [1, 1, 1, 1, 1, 1, 1, 1],
        }
    )
    return sample, True


def style_plotly_light(fig):
    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#15291e", size=12),
        xaxis=dict(
            tickfont=dict(color="#15291e"),
            title_font=dict(color="#15291e"),
            gridcolor="#e8eee4",
        ),
        yaxis=dict(
            tickfont=dict(color="#15291e"),
            title_font=dict(color="#15291e"),
            gridcolor="#e8eee4",
        ),
        legend=dict(font=dict(color="#15291e")),
        margin=dict(l=12, r=12, t=20, b=12),
    )
    return fig


def classify_rarity(reporting_pct: float) -> str:
    for label, upper_bound in RARITY_TIERS:
        if reporting_pct < upper_bound:
            return label
    return RARITY_TIERS[-1][0]


def infer_season_pattern(month_checklist_counts: pd.Series, total_checklists: int) -> str:
    if total_checklists <= 0 or month_checklist_counts.empty:
        return "Insufficient data"
    winter_chk = month_checklist_counts.reindex(
        SEASON_WINDOWS["Winter Corridor (Nov–Mar)"], fill_value=0
    ).sum()
    winter_share = (winter_chk / total_checklists) * 100.0
    active_month_span = int((month_checklist_counts > 0).sum())

    if total_checklists >= 15 and winter_share >= 80.0:
        return "Winter Corridor (Nov–Mar)"
    if total_checklists >= 15 and winter_share <= 25.0:
        return "Warm / Monsoon Season (Apr–Oct)"
    if active_month_span >= 9:
        return "Year-Round Resident"
    return "Seasonal Stopover / Patchy"


def apply_filters(
    df: pd.DataFrame,
    years: Iterable[int],
    complete_only: bool,
    approved_only: bool,
    locality: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    district_df = df.copy()
    year_list = list(years)
    if year_list and "year" in district_df.columns:
        district_df = district_df[district_df["year"].isin(year_list)]
    if complete_only and "is_complete" in district_df.columns:
        district_df = district_df[district_df["is_complete"] == True]
    if approved_only and "APPROVED" in district_df.columns:
        district_df = district_df[district_df["APPROVED"] == 1]

    view_df = district_df
    if locality != "All Localities" and "LOCALITY" in district_df.columns:
        view_df = district_df[district_df["LOCALITY"] == locality]

    return district_df, view_df


def compute_species_table(view_df: pd.DataFrame, district_df: pd.DataFrame) -> pd.DataFrame:
    if view_df.empty:
        return pd.DataFrame(
            columns=[
                "COMMON NAME",
                "SCIENTIFIC NAME",
                "checklists",
                "pct_checklists",
                "district_pct",
                "rarity_tier",
                "total_individuals",
            ]
        )

    view_total_chk = view_df["SAMPLING EVENT IDENTIFIER"].nunique()
    dist_total_chk = district_df["SAMPLING EVENT IDENTIFIER"].nunique()

    dist_counts = (
        district_df.groupby("COMMON NAME")["SAMPLING EVENT IDENTIFIER"]
        .nunique()
        .rename("district_checklists")
    )
    dist_pct = (
        (dist_counts / dist_total_chk * 100.0)
        if dist_total_chk > 0
        else dist_counts.astype(float) * 0.0
    ).rename("district_pct")

    if "obs_count_num" in view_df.columns:
        counts_numeric = pd.to_numeric(view_df["obs_count_num"], errors="coerce")
        indiv_by_sp = (
            view_df.assign(_n=counts_numeric)
            .groupby("COMMON NAME", dropna=False)["_n"]
            .sum(min_count=1)
            .rename("total_individuals")
        )
    else:
        indiv_by_sp = (
            view_df.groupby("COMMON NAME", dropna=False)
            .size()
            .astype(float)
            .rename("total_individuals")
        )

    summary = (
        view_df.groupby(["COMMON NAME", "SCIENTIFIC NAME"], dropna=False)[
            "SAMPLING EVENT IDENTIFIER"
        ]
        .nunique()
        .reset_index(name="checklists")
    )
    summary["pct_checklists"] = (
        (summary["checklists"] / view_total_chk * 100.0) if view_total_chk > 0 else 0.0
    )
    summary["rarity_tier"] = summary["pct_checklists"].apply(classify_rarity)

    return (
        summary.merge(dist_counts, on="COMMON NAME", how="left")
        .merge(dist_pct, on="COMMON NAME", how="left")
        .merge(indiv_by_sp, on="COMMON NAME", how="left")
    )


def build_species_summary(
    common_name: str, view_df: pd.DataFrame, district_df: pd.DataFrame
) -> SpeciesSummary | None:
    sp_view = view_df[view_df["COMMON NAME"] == common_name]
    if sp_view.empty:
        return None

    sp_dist = district_df[district_df["COMMON NAME"] == common_name]
    sci_vals = sp_view["SCIENTIFIC NAME"].dropna().astype(str)
    sci_name = sci_vals.iloc[0] if not sci_vals.empty else "—"

    view_total_chk = view_df["SAMPLING EVENT IDENTIFIER"].nunique()
    sp_view_chk = sp_view["SAMPLING EVENT IDENTIFIER"].nunique()
    view_freq_pct = (sp_view_chk / view_total_chk * 100.0) if view_total_chk > 0 else 0.0

    dist_total_chk = district_df["SAMPLING EVENT IDENTIFIER"].nunique()
    sp_dist_chk = sp_dist["SAMPLING EVENT IDENTIFIER"].nunique()
    dist_freq_pct = (sp_dist_chk / dist_total_chk * 100.0) if dist_total_chk > 0 else 0.0

    month_chk = sp_view.groupby("month")["SAMPLING EVENT IDENTIFIER"].nunique()
    peak_m = int(month_chk.idxmax()) if not month_chk.empty else None
    peak_month = MONTH_LABELS.get(peak_m, "—") if peak_m else "—"

    active_months = (
        ", ".join(
            MONTH_LABELS[int(m)] for m in sorted(sp_view["month"].dropna().unique().tolist())
        )
        or "—"
    )
    active_years = (
        ", ".join(str(int(y)) for y in sorted(sp_view["year"].dropna().unique().tolist()))
        or "—"
    )

    loc_counts = sp_view["LOCALITY"].dropna().value_counts()
    top_hotspot = str(loc_counts.index[0]) if not loc_counts.empty else "—"

    mean_cnt: float | None = None
    max_cnt: int | None = None
    if "obs_count_num" in sp_view.columns:
        valid_counts = pd.to_numeric(sp_view["obs_count_num"], errors="coerce").dropna()
        if not valid_counts.empty:
            mean_cnt = float(valid_counts.mean())
            max_cnt = int(valid_counts.max())

    return SpeciesSummary(
        common_name=common_name,
        scientific_name=sci_name,
        view_checklists=sp_view_chk,
        district_checklists=sp_dist_chk,
        view_freq_pct=view_freq_pct,
        district_freq_pct=dist_freq_pct,
        rarity_tier=classify_rarity(view_freq_pct),
        season_pattern=infer_season_pattern(month_chk, sp_view_chk),
        peak_month=peak_month,
        active_months=active_months,
        active_years=active_years,
        top_hotspot=top_hotspot,
        mean_count=mean_cnt,
        max_count=max_cnt,
    )


@st.cache_data(ttl=3600, show_spinner="Fetching iNaturalist observations...")
def fetch_inat_context(scientific_name: str, common_name: str) -> dict:
    query = (
        scientific_name.strip()
        if scientific_name and scientific_name != "—"
        else common_name.strip()
    )
    if not query:
        return {"ok": False, "error": "Missing taxon name."}

    try:
        response = requests.get(
            INAT_OBS_ENDPOINT,
            params={
                "q": query,
                "iconic_taxa": "Aves",
                "per_page": 25,
                "order": "desc",
                "order_by": "created_at",
            },
            headers={"User-Agent": "Flyway-Pune/1.0"},
            timeout=6,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    results = payload.get("results", []) or []
    annotations: dict[str, int] = {}
    notes: list[dict[str, str]] = []
    photos: list[dict[str, str]] = []

    for row in results:
        obs_id = row.get("id")
        obs_url = row.get("uri") or f"https://www.inaturalist.org/observations/{obs_id}"
        place = row.get("place_guess") or "Location not specified"
        obs_date = row.get("observed_on") or ""
        description = (row.get("description") or "").strip()

        for ann in row.get("annotations") or []:
            attr = (ann.get("controlled_attribute") or {}).get("label")
            val = (ann.get("controlled_value") or {}).get("label")
            if attr and val:
                tag = f"{attr}: {val}"
                annotations[tag] = annotations.get(tag, 0) + 1

        if description and len(notes) < 5:
            trimmed = description[:200] + ("..." if len(description) > 200 else "")
            notes.append(
                {
                    "date": obs_date or "N/A",
                    "place": place,
                    "note": trimmed,
                    "url": obs_url,
                }
            )

        for photo in row.get("photos") or []:
            url = photo.get("url")
            if url and len(photos) < 3:
                photos.append(
                    {
                        "url": str(url).replace("square", "medium"),
                        "caption": f"{place} ({obs_date})" if obs_date else place,
                    }
                )

    ranked_annotations = sorted(
        annotations.items(), key=lambda item: item[1], reverse=True
    )[:8]
    return {
        "ok": True,
        "query": query,
        "total_results": int(payload.get("total_results", 0) or 0),
        "annotations": ranked_annotations,
        "notes": notes,
        "photos": photos,
    }


def render_flyway_species_card(
    common_name: str, view_df: pd.DataFrame, district_df: pd.DataFrame, key_prefix: str
) -> None:
    profile = build_species_summary(common_name, view_df, district_df)
    if profile is None:
        st.info("No records available for this species under the active filters.")
        return

    sp_rows = view_df[view_df["COMMON NAME"] == common_name]
    flock_text = (
        f"~{profile.mean_count:.1f} avg · {profile.max_count:,} max"
        if profile.mean_count is not None and profile.max_count is not None
        else "Count not logged"
    )

    st.markdown(
        f"""
        <div class="flyway-card">
            <div class="species-heading">{profile.common_name} <span class="species-sci">({profile.scientific_name})</span></div>
            <div style="margin-top:0.45rem;">
                <span class="flyway-pill">{profile.rarity_tier}</span>
                <span class="flyway-pill-soft">{profile.season_pattern}</span>
                <span class="flyway-pill-soft">Peak: {profile.peak_month}</span>
            </div>
            <hr style="border:none;border-top:1px solid #e3ebe0;margin:0.85rem 0;">
            <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.75rem;">
                <div>
                    <div class="meta-label">Flock &amp; Count</div>
                    <div class="meta-value">{flock_text}</div>
                </div>
                <div>
                    <div class="meta-label">Checklist Presence</div>
                    <div class="meta-value">{profile.view_checklists:,} view ({profile.view_freq_pct:.3f}%) · {profile.district_checklists:,} Pune</div>
                </div>
                <div>
                    <div class="meta-label">Primary Hotspot</div>
                    <div class="meta-value">{profile.top_hotspot}</div>
                </div>
                <div>
                    <div class="meta-label">Active Window</div>
                    <div class="meta-value">{profile.active_months} ({profile.active_years})</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_hotspots = (
        sp_rows["LOCALITY"]
        .dropna()
        .value_counts()
        .head(5)
        .reset_index(name="Sightings")
        .rename(columns={"LOCALITY": "Hotspot"})
    )
    if not top_hotspots.empty:
        st.dataframe(top_hotspots, width="stretch", hide_index=True)

    active_key = f"inat_active_{key_prefix}"
    safe_slug = "".join(ch if ch.isalnum() else "_" for ch in profile.common_name)
    if st.button(
        f"Fetch iNaturalist behavior, notes & photos — {profile.common_name}",
        key=f"inat_btn_{key_prefix}_{safe_slug}",
    ):
        st.session_state[active_key] = profile.common_name

    if st.session_state.get(active_key) == profile.common_name:
        inat = fetch_inat_context(profile.scientific_name, profile.common_name)
        with st.container(border=True):
            if not inat.get("ok"):
                st.caption(f"iNaturalist lookup unavailable: {inat.get('error')}")
            else:
                st.caption(
                    f"iNaturalist Aves match for *{inat['query']}* — **{inat['total_results']:,}** total records (25 recent sampled)"
                )
                if inat["annotations"]:
                    st.markdown("**Behavior / Life-Stage / Sex Annotations**")
                    st.dataframe(
                        pd.DataFrame(
                            inat["annotations"], columns=["Annotation", "Sample Count"]
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("No behavior/life-stage annotations in the sampled observations.")

                if inat["notes"]:
                    st.markdown("**Field Notes**")
                    for item in inat["notes"]:
                        st.markdown(
                            f"- **{item['date']}** · *{item['place']}* — {item['note']} ([view]({item['url']}))"
                        )

                if inat["photos"]:
                    st.markdown("**Recent Observation Photos**")
                    p_cols = st.columns(len(inat["photos"]))
                    for idx, photo in enumerate(inat["photos"]):
                        with p_cols[idx]:
                            st.image(
                                photo["url"],
                                caption=photo["caption"],
                                width="stretch",
                            )


def run_app() -> None:
    st.markdown(FLYWAY_CSS, unsafe_allow_html=True)

    st.sidebar.markdown("### Flyway Pune Filters")
    uploaded_file = st.sidebar.file_uploader(
        "Upload eBird dataset (.parquet or .csv)",
        type=["parquet", "csv"],
        key="flyway_dataset_uploader",
    )

    df, is_demo = load_observations(uploaded_file)

    st.markdown(
        """
        <div class="flyway-hero">
            <div class="flyway-title">🪶 Flyway Pune</div>
            <div class="flyway-sub">Migration Tracker &amp; Biodiversity Explorer · Pune District (2021–2025 · IN-MH-PU)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_demo:
        st.info(
            "Sample preview active. Dataset will load automatically once available, or upload a `.parquet` / `.csv` file in the sidebar."
        )

    if uploaded_file is not None:
        st.sidebar.markdown(f"**Source:** `{uploaded_file.name}`")
    elif PARQUET_PATH.exists():
        ts = pd.to_datetime(PARQUET_PATH.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")
        st.sidebar.markdown(f"**Dataset:** `{PARQUET_PATH.name}`  \n**Updated:** {ts}")
    elif CSV_PATH.exists():
        ts = pd.to_datetime(CSV_PATH.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")
        st.sidebar.markdown(f"**Dataset:** `{CSV_PATH.name}`  \n**Updated:** {ts}")
    elif PARQUET_URL.strip():
        st.sidebar.markdown("**Source:** Hugging Face Hub (`pune_ebd_2021_2025.parquet`)")

    if st.sidebar.button("Reload Dataset", key="reload_dataset_btn"):
        st.cache_data.clear()
        st.rerun()

    available_years = (
        sorted(df["year"].dropna().astype(int).unique().tolist())
        if "year" in df.columns
        else []
    )
    selected_years = st.sidebar.multiselect(
        "Years", available_years, default=available_years, key="filter_years"
    )
    complete_only = st.sidebar.checkbox(
        "Complete checklists only", value=True, key="filter_complete_only"
    )
    approved_only = (
        st.sidebar.checkbox("Approved records only", value=False, key="filter_approved_only")
        if "APPROVED" in df.columns
        else False
    )

    top_localities = (
        df["LOCALITY"].dropna().value_counts().head(50).index.tolist()
        if "LOCALITY" in df.columns
        else []
    )
    selected_locality = st.sidebar.selectbox(
        "Locality / Hotspot (Top 50)",
        ["All Localities"] + top_localities,
        key="filter_locality",
    )

    district_df, view_df = apply_filters(
        df=df,
        years=selected_years,
        complete_only=complete_only,
        approved_only=approved_only,
        locality=selected_locality,
    )

    view_checklists = (
        view_df["SAMPLING EVENT IDENTIFIER"].nunique() if not view_df.empty else 0
    )
    species_table = compute_species_table(view_df, district_df)

    tab_explore, tab_sightings, tab_corridor = st.tabs(
        ["🗺️ Explore & Rarity", "🐦 Species & Feed", "🧭 Migration Corridor"]
    )

    with tab_explore:
        rare_n = (
            int((species_table["pct_checklists"] < 0.05).sum())
            if not species_table.empty
            else 0
        )
        species_n = view_df["COMMON NAME"].nunique() if not view_df.empty else 0

        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-label">Sighting Rows</div>
                    <div class="kpi-val">{len(view_df):,}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Checklists</div>
                    <div class="kpi-val">{view_checklists:,}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Species Logged</div>
                    <div class="kpi-val">{species_n:,}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Vagrant / Rare (&lt;0.05%)</div>
                    <div class="kpi-val">{rare_n:,}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if view_df.empty:
            st.warning("No records match the active filter combination.")
        else:
            left, right = st.columns([1.15, 1])

            with left:
                with st.container(border=True):
                    st.subheader("Most Frequently Recorded Species")
                    top_n = st.slider(
                        "Species shown", min_value=5, max_value=25, value=10, key="exp_top_n"
                    )
                    top_sp = (
                        view_df["COMMON NAME"]
                        .value_counts()
                        .head(top_n)
                        .reset_index(name="Records")
                        .rename(columns={"COMMON NAME": "Species"})
                    )
                    fig_sp = px.bar(
                        top_sp.iloc[::-1],
                        x="Records",
                        y="Species",
                        orientation="h",
                        color_discrete_sequence=["#1f5434"],
                    )
                    st.plotly_chart(style_plotly_light(fig_sp), width="stretch")

            with right:
                with st.container(border=True):
                    st.subheader("Monthly Checklist Pulse")
                    monthly_chk = (
                        view_df.groupby("month", as_index=False)["SAMPLING EVENT IDENTIFIER"]
                        .nunique()
                        .rename(columns={"SAMPLING EVENT IDENTIFIER": "Checklists"})
                        .sort_values("month")
                    )
                    monthly_chk["Month"] = monthly_chk["month"].map(MONTH_LABELS)
                    fig_mo = px.line(
                        monthly_chk,
                        x="Month",
                        y="Checklists",
                        markers=True,
                        color_discrete_sequence=["#1f5434"],
                    )
                    st.plotly_chart(style_plotly_light(fig_mo), width="stretch")

            with st.container(border=True):
                st.subheader("Rarity Finder")
                st.caption(
                    "Filter birds by checklist reporting rate, search by name, and open a field card below."
                )
                f1, f2, f3 = st.columns([2, 1, 2])
                tier_labels = [label for label, _ in RARITY_TIERS]
                with f1:
                    chosen_tiers = st.multiselect(
                        "Rarity tiers",
                        tier_labels,
                        default=tier_labels[:2],
                        key="rarity_tiers_select",
                    )
                with f2:
                    min_chk = st.number_input(
                        "Min checklists",
                        min_value=1,
                        max_value=1000,
                        value=1,
                        key="rarity_min_chk",
                    )
                with f3:
                    search_q = (
                        st.text_input("Search species name", "", key="rarity_search_q")
                        .strip()
                        .lower()
                    )

                rarity_df = species_table[
                    species_table["rarity_tier"].isin(chosen_tiers)
                    & (species_table["checklists"] >= min_chk)
                ].copy()
                if search_q:
                    rarity_df = rarity_df[
                        rarity_df["COMMON NAME"].fillna("").str.lower().str.contains(search_q)
                        | rarity_df["SCIENTIFIC NAME"].fillna("").str.lower().str.contains(search_q)
                    ]

                rarity_df = rarity_df.sort_values(
                    ["checklists", "COMMON NAME"], ascending=[True, True]
                )
                st.markdown(f"**Matching species:** {len(rarity_df):,}")

                st.dataframe(
                    rarity_df[
                        [
                            "COMMON NAME",
                            "SCIENTIFIC NAME",
                            "rarity_tier",
                            "checklists",
                            "pct_checklists",
                            "district_pct",
                            "total_individuals",
                        ]
                    ]
                    .head(100)
                    .assign(
                        pct_checklists=lambda d: d["pct_checklists"].round(4),
                        district_pct=lambda d: d["district_pct"].round(4),
                        total_individuals=lambda d: d["total_individuals"].fillna(0).astype(int),
                    ),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "COMMON NAME": "Species",
                        "SCIENTIFIC NAME": "Scientific Name",
                        "rarity_tier": "Tier",
                        "checklists": "Checklists",
                        "pct_checklists": "View %",
                        "district_pct": "Pune %",
                        "total_individuals": "Individuals",
                    },
                )

            if not rarity_df.empty:
                picked_rare = st.selectbox(
                    "Inspect species card",
                    rarity_df["COMMON NAME"].dropna().tolist(),
                    key="rarity_card_select",
                )
                render_flyway_species_card(
                    picked_rare, view_df, district_df, key_prefix="rarity"
                )

    with tab_sightings:
        if view_df.empty:
            st.warning("No records match the active filter combination.")
        else:
            st.subheader("Species Field Card")
            all_birds = sorted(view_df["COMMON NAME"].dropna().unique().tolist())
            selected_bird = st.selectbox(
                "Choose a bird species", all_birds, key="feed_bird_select"
            )
            render_flyway_species_card(
                selected_bird, view_df, district_df, key_prefix="species"
            )

            st.subheader("Recent Sightings Feed")
            feed_cols = [
                c
                for c in [
                    "OBSERVATION DATE",
                    "COMMON NAME",
                    "SCIENTIFIC NAME",
                    "LOCALITY",
                    "obs_count_num",
                ]
                if c in view_df.columns
            ]
            st.dataframe(
                view_df[feed_cols].tail(25).iloc[::-1],
                width="stretch",
                hide_index=True,
                column_config={
                    "OBSERVATION DATE": "Date",
                    "COMMON NAME": "Species",
                    "SCIENTIFIC NAME": "Scientific Name",
                    "LOCALITY": "Hotspot / Locality",
                    "obs_count_num": "Count",
                },
            )

    with tab_corridor:
        st.subheader("Migration Corridor & Seasonality")
        st.caption(
            "Detection rate = (checklists reporting species in month ÷ total checklists in month) × 100."
        )

        if view_df.empty:
            st.warning("No records match the active filter combination.")
        else:
            month_effort = (
                view_df.groupby("month")["SAMPLING EVENT IDENTIFIER"]
                .nunique()
                .rename("month_checklists")
            )

            c_sp, c_min = st.columns([2.2, 1])
            all_sp = sorted(view_df["COMMON NAME"].dropna().unique().tolist())
            defaults = [
                s
                for s in [
                    "Bar-headed Goose",
                    "Amur Falcon",
                    "Eurasian Wigeon",
                    "Red-vented Bulbul",
                ]
                if s in all_sp
            ] or all_sp[:3]

            with c_sp:
                tracked = st.multiselect(
                    "Track species", all_sp, default=defaults, key="corridor_tracked_sp"
                )
            with c_min:
                min_m_chk = st.number_input(
                    "Min checklists / month",
                    min_value=1,
                    max_value=1000,
                    value=25,
                    key="corridor_min_m_chk",
                )

            if tracked:
                mig_df = (
                    view_df[view_df["COMMON NAME"].isin(tracked)]
                    .groupby(["COMMON NAME", "month"])["SAMPLING EVENT IDENTIFIER"]
                    .nunique()
                    .reset_index(name="sp_chk")
                    .merge(month_effort, on="month", how="left")
                )
                mig_df = mig_df[mig_df["month_checklists"] >= min_m_chk].copy()
                mig_df["detection_pct"] = (
                    mig_df["sp_chk"] / mig_df["month_checklists"] * 100.0
                )
                mig_df["Month"] = pd.Categorical(
                    mig_df["month"].map(MONTH_LABELS), categories=MONTH_ORDER, ordered=True
                )
                mig_df = mig_df.sort_values(["COMMON NAME", "month"])

                with st.container(border=True):
                    fig_mig = px.line(
                        mig_df,
                        x="Month",
                        y="detection_pct",
                        color="COMMON NAME",
                        markers=True,
                        labels={
                            "detection_pct": "Detection Rate (%)",
                            "COMMON NAME": "Species",
                        },
                    )
                    st.plotly_chart(style_plotly_light(fig_mig), width="stretch")

                focus_sp = tracked[0]
                with st.container(border=True):
                    st.markdown(f"#### Year × Month Detection Matrix — {focus_sp}")

                    ym_sp = (
                        view_df[view_df["COMMON NAME"] == focus_sp]
                        .groupby(["year", "month"])["SAMPLING EVENT IDENTIFIER"]
                        .nunique()
                        .reset_index(name="sp_chk")
                    )
                    ym_all = (
                        view_df.groupby(["year", "month"])["SAMPLING EVENT IDENTIFIER"]
                        .nunique()
                        .reset_index(name="all_chk")
                    )
                    ym = ym_all.merge(ym_sp, on=["year", "month"], how="left")
                    ym["sp_chk"] = ym["sp_chk"].fillna(0)
                    ym["rate_pct"] = ym.apply(
                        lambda r: round(r["sp_chk"] / r["all_chk"] * 100.0, 2)
                        if r["all_chk"] >= min_m_chk
                        else pd.NA,
                        axis=1,
                    )
                    ym["Year"] = ym["year"].astype(int).astype(str)
                    ym["Month"] = pd.Categorical(
                        ym["month"].map(MONTH_LABELS), categories=MONTH_ORDER, ordered=True
                    )

                    matrix = (
                        ym.pivot(index="Year", columns="Month", values="rate_pct")
                        .reindex(columns=MONTH_ORDER)
                        .sort_index(ascending=False)
                    )
                    fig_hm = px.imshow(
                        matrix,
                        aspect="auto",
                        color_continuous_scale="YlGnBu",
                        labels={"color": "Detection %"},
                    )
                    fig_hm.update_yaxes(type="category")
                    fig_hm.update_layout(
                        height=max(240, 85 * len(matrix)),
                        paper_bgcolor="#ffffff",
                        font=dict(color="#15291e"),
                    )
                    st.plotly_chart(fig_hm, width="stretch")

            with st.container(border=True):
                st.markdown("#### Seasonal Corridor Ranking")
                s1, s2 = st.columns([2, 1])
                with s1:
                    window_choice = st.selectbox(
                        "Season corridor",
                        list(SEASON_WINDOWS.keys()),
                        index=0,
                        key="corridor_season_choice",
                    )
                with s2:
                    min_sp_chk = st.slider(
                        "Min checklists / species",
                        min_value=10,
                        max_value=500,
                        value=100,
                        key="corr_min_chk",
                    )

                by_month = (
                    view_df.groupby(["COMMON NAME", "month"])["SAMPLING EVENT IDENTIFIER"]
                    .nunique()
                    .unstack(fill_value=0)
                )
                by_month["total_checklists"] = by_month.sum(axis=1)
                win_cols = [m for m in SEASON_WINDOWS[window_choice] if m in by_month.columns]
                by_month["window_share_pct"] = (
                    by_month[win_cols].sum(axis=1)
                    / by_month["total_checklists"].replace(0, pd.NA)
                    * 100.0
                )
                ranked = (
                    by_month[by_month["total_checklists"] >= min_sp_chk]
                    .dropna(subset=["window_share_pct"])
                    .sort_values(
                        ["window_share_pct", "total_checklists"], ascending=[False, False]
                    )
                    .reset_index()
                )
                st.dataframe(
                    ranked[["COMMON NAME", "total_checklists", "window_share_pct"]]
                    .head(25)
                    .assign(window_share_pct=lambda d: d["window_share_pct"].round(1)),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "COMMON NAME": "Species",
                        "total_checklists": "Checklists",
                        "window_share_pct": f"{window_choice} Share (%)",
                    },
                )


if __name__ == "__main__":
    try:
        run_app()
    except Exception as exc:
        st.error(f"Error rendering dashboard: {exc}")
        st.exception(exc)