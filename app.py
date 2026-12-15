"""
Tourism Experience Analytics - Streamlit dashboard
Run locally :  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from data_prep import DATA_DIR, MONTHS, build_master, find_file

st.set_page_config(page_title="Tourism Experience Analytics", page_icon="🌴", layout="wide")

MASTER = find_file("tourism_master.csv.gz")
MODE_ORDER = ["Business", "Couples", "Family", "Friends", "Solo"]


# ----------------------------------------------------------------------------- data
def _data_missing() -> bool:
    return not MASTER.exists() and not find_file("Transaction.xlsx").exists()


@st.cache_data(show_spinner="Loading data ...")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(MASTER) if MASTER.exists() else build_master()
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@st.cache_data(show_spinner=False)
def catalogue_stats() -> pd.DataFrame:
    """Type mix of the full 1,698-row attraction catalogue (Updated_Item.xlsx)."""
    from data_prep import build_attraction_table, load_raw
    return build_attraction_table(load_raw())


def weighted_rating(g: pd.DataFrame, m: int) -> pd.DataFrame:
    """IMDB-style Bayesian average:  (v/(v+m))*R + (m/(v+m))*C  -> plain maths, not ML."""
    C = g["avg_rating"].mean() if "C" not in g else g["C"]
    v, R = g["reviews"], g["avg_rating"]
    return (v / (v + m)) * R + (m / (v + m)) * C


def summarise(df: pd.DataFrame, by) -> pd.DataFrame:
    return (df.groupby(by, observed=True)
              .agg(reviews=("Rating", "size"), avg_rating=("Rating", "mean"))
              .reset_index())


if _data_missing():
    st.error("Data files not found. The `data/` folder is missing in this repository.")
    st.markdown("""
Your GitHub repo must contain a folder named **`data`** (all lowercase) next to `app.py`, with these files inside:
`tourism_master.csv.gz` (enough on its own) **or** all the Excel files
(`Transaction.xlsx, User.xlsx, City.xlsx, Country.xlsx, Region.xlsx, Continent.xlsx, Mode.xlsx, Type.xlsx, Item.xlsx, Updated_Item.xlsx`).

Folder names are case-sensitive on Streamlit Cloud (`Data` is not the same as `data`).
""")
    here = Path(__file__).parent
    st.code("\n".join(sorted(str(p.relative_to(here)) for p in here.rglob("*")
                            if ".git" not in p.parts and "__pycache__" not in p.parts)[:60]), language="text")
    st.caption("Above: files Streamlit can see in your repo.")
    st.stop()

df_all = load_data()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("🌴 Tourism Analytics")
page = st.sidebar.radio("Go to", [
    "1 · Overview", "2 · Attractions", "3 · Visitors & Geography", "4 · Time Trends",
    "5 · Visit Mode", "6 · Rating Deep-Dive", "7 · Recommender (rule-based)", "8 · Data Explorer"])

st.sidebar.markdown("---")
st.sidebar.subheader("Global filters")
y0, y1 = int(df_all.VisitYear.min()), int(df_all.VisitYear.max())
years = st.sidebar.slider("Visit year", y0, y1, (y0, y1))
modes = st.sidebar.multiselect("Visit mode", MODE_ORDER, default=MODE_ORDER)
conts = st.sidebar.multiselect("Visitor continent", sorted(df_all.UserContinent.unique()),
                               default=sorted(df_all.UserContinent.unique()))
areas = st.sidebar.multiselect("Attraction area", sorted(df_all.AttractionArea.unique()),
                               default=sorted(df_all.AttractionArea.unique()))

df = df_all[df_all.VisitYear.between(*years) & df_all.VisitMode.isin(modes)
            & df_all.UserContinent.isin(conts) & df_all.AttractionArea.isin(areas)]
if df.empty:
    st.warning("No data for the selected filters.")
    st.stop()
st.sidebar.caption(f"{len(df):,} of {len(df_all):,} reviews selected")

# ----------------------------------------------------------------------------- 1 overview
if page.startswith("1"):
    st.title("🌴 Tourism Experience Analytics")
    st.caption("Exploratory data analysis of tourist reviews - 10 source tables joined into one dataset. No machine learning.")
    c = st.columns(5)
    c[0].metric("Reviews", f"{len(df):,}")
    c[1].metric("Unique visitors", f"{df.UserId.nunique():,}")
    c[2].metric("Attractions reviewed", df.AttractionId.nunique())
    c[3].metric("Visitor countries", df.UserCountry.nunique())
    c[4].metric("Average rating", f"{df.Rating.mean():.2f} / 5")

    a, b = st.columns(2)
    rc = df.Rating.value_counts().sort_index().reset_index()
    rc.columns = ["Rating", "Reviews"]
    a.plotly_chart(px.bar(rc, x="Rating", y="Reviews", text="Reviews", title="Rating distribution",
                          color="Rating", color_continuous_scale="RdYlGn"), width="stretch")
    sc = df.Sentiment.value_counts().reset_index()
    sc.columns = ["Sentiment", "Reviews"]
    b.plotly_chart(px.pie(sc, names="Sentiment", values="Reviews", hole=.45, title="Review sentiment",
                          color="Sentiment", color_discrete_map={"Positive (4-5)": "#2ca02c",
                          "Neutral (3)": "#ffbf00", "Negative (1-2)": "#d62728"}), width="stretch")

    st.subheader("Key insights (update with the filters)")
    att = summarise(df, "Attraction")
    top_vol = att.sort_values("reviews", ascending=False).iloc[0]
    big = att[att.reviews >= 100].sort_values("avg_rating", ascending=False)
    top_cont = df.UserContinent.value_counts().idxmax()
    top_mode = df.VisitMode.value_counts().idxmax()
    peak_m = df.groupby("MonthName").size().idxmax()
    pos = (df.Rating >= 4).mean()
    st.markdown(f"""
- **{pos:.0%}** of reviews are positive (4-5 stars); only **{(df.Rating <= 2).mean():.0%}** are negative.
- Most reviewed attraction: **{top_vol.Attraction}** ({int(top_vol.reviews):,} reviews, avg {top_vol.avg_rating:.2f}).
- Best-rated attraction with 100+ reviews: **{big.iloc[0].Attraction if len(big) else 'n/a'}**{f' ({big.iloc[0].avg_rating:.2f})' if len(big) else ''}.
- Most visitors come from **{top_cont}**; the most common travel group is **{top_mode}**.
- Busiest month: **{peak_m}**.
""")

    with st.expander("How the 10 tables are joined (data model)"):
        st.markdown("""
| Table | Join key | Adds |
|---|---|---|
| Transaction (52,930 rows) | - | one row per review: user, year, month, visit mode id, attraction, rating |
| Mode | VisitMode = VisitModeId | Business / Couples / Family / Friends / Solo |
| User | UserId | continent, region, country, city ids |
| Continent / Region / Country / City | ids from User | readable visitor location |
| Updated_Item (1,698 rows) | AttractionId | attraction name, address, type |
| Type | AttractionTypeId | readable type for the 30 original attractions |
| Item (30 rows) | AttractionId | the 30 attractions that actually have reviews |
""")
    with st.expander("Data-quality notes (cleaning decisions)"):
        st.markdown("""
* **No duplicates** in Transaction / User ids; **no missing ratings**.
* `-` is the dataset's placeholder for *unknown* in the location tables -> converted to missing values.
* Country -> Region -> Continent ids in `User` were made consistent with the lookup tables (1 region and 1 continent id corrected).
* About 6,000 users have a `CityId` that belongs to a different country, so **city-level analysis is avoided**; country/region/continent are used instead.
* 4 users have no `CityId` (and 32 reviews have no region) -> kept, shown as *missing* only where relevant.
* `Updated_Item.AttractionTypeId` is **mixed**: numeric ids (30 rows, look up in Type) and text such as *Museum / Temple / Beach* (1,668 rows). Both are merged into one `AttractionType` column.
* The 30 reviewed attractions are all in **Indonesia** (Bali = city id 1, Malang = 2, Yogyakarta = 3). These ids do **not** match `City.xlsx` (where id 1 = Douala), so attraction location is **not** joined to the City table.
* The 1,668 extra rows in Updated_Item have **no reviews** (ids >= 1298), so they only appear in the catalogue view.
* Visits from 2020 onward are very few (COVID period) - treat those years with care.
""")

# ----------------------------------------------------------------------------- 2 attractions
elif page.startswith("2"):
    st.title("🏝️ Attractions")
    att = summarise(df, ["Attraction", "AttractionType", "AttractionArea"])
    min_rev = st.slider("Minimum reviews (for the 'best rated' ranking)", 1, 500, 50)
    n = st.slider("How many to show", 5, 30, 10)

    a, b = st.columns(2)
    top = att.sort_values("reviews", ascending=False).head(n)
    a.plotly_chart(px.bar(top.sort_values("reviews"), x="reviews", y="Attraction", orientation="h",
                          color="AttractionArea", title=f"Top {n} most reviewed"), width="stretch")
    best = att[att.reviews >= min_rev].sort_values("avg_rating", ascending=False).head(n)
    b.plotly_chart(px.bar(best.sort_values("avg_rating"), x="avg_rating", y="Attraction", orientation="h",
                          color="AttractionArea", range_x=[1, 5],
                          title=f"Top {n} best rated (>= {min_rev} reviews)"), width="stretch")

    st.plotly_chart(px.scatter(att, x="reviews", y="avg_rating", size="reviews", color="AttractionType",
                               hover_name="Attraction", log_x=True,
                               title="Popularity vs satisfaction (each dot = one attraction)"),
                    width="stretch")

    t = summarise(df, "AttractionType").sort_values("reviews", ascending=False)
    c, d = st.columns(2)
    c.plotly_chart(px.bar(t, x="AttractionType", y="reviews", title="Reviews by attraction type"), width="stretch")
    d.plotly_chart(px.bar(t.sort_values("avg_rating"), x="avg_rating", y="AttractionType", orientation="h",
                          range_x=[1, 5], title="Average rating by attraction type"), width="stretch")

    ar = summarise(df, "AttractionArea")
    e, f = st.columns(2)
    e.plotly_chart(px.pie(ar, names="AttractionArea", values="reviews", title="Share of reviews by area", hole=.4), width="stretch")
    f.plotly_chart(px.bar(ar, x="AttractionArea", y="avg_rating", range_y=[1, 5], text_auto=".2f",
                          title="Average rating by area"), width="stretch")

    st.subheader("Full attraction table")
    st.dataframe(att.sort_values("reviews", ascending=False).round(2), width="stretch", hide_index=True)

    with st.expander("Whole attraction catalogue (Updated_Item.xlsx, 1,698 rows)"):
        cat = catalogue_stats()
        ct = cat.AttractionType.value_counts().reset_index()
        ct.columns = ["AttractionType", "Attractions"]
        st.plotly_chart(px.bar(ct, x="AttractionType", y="Attractions", title="Attractions in the catalogue by type"), width="stretch")
        st.caption("Only the first 30 catalogue rows have reviews; the rest are listings without visitor feedback.")

# ----------------------------------------------------------------------------- 3 geography
elif page.startswith("3"):
    st.title("🌍 Visitors & Geography")
    a, b = st.columns(2)
    cont = summarise(df, "UserContinent")
    a.plotly_chart(px.pie(cont, names="UserContinent", values="reviews", hole=.4, title="Reviews by visitor continent"), width="stretch")
    b.plotly_chart(px.bar(cont.sort_values("avg_rating"), x="avg_rating", y="UserContinent", orientation="h",
                          range_x=[1, 5], text_auto=".2f", title="Average rating by visitor continent"), width="stretch")

    n = st.slider("Top N countries", 5, 25, 15)
    ctry = summarise(df, "UserCountry").sort_values("reviews", ascending=False)
    a, b = st.columns(2)
    a.plotly_chart(px.bar(ctry.head(n).sort_values("reviews"), x="reviews", y="UserCountry", orientation="h",
                          title=f"Top {n} visitor countries"), width="stretch")
    big = ctry[ctry.reviews >= 100].sort_values("avg_rating", ascending=False).head(n)
    b.plotly_chart(px.bar(big.sort_values("avg_rating"), x="avg_rating", y="UserCountry", orientation="h",
                          range_x=[1, 5], title=f"Highest-rating countries (>= 100 reviews)"), width="stretch")

    st.plotly_chart(px.choropleth(ctry, locations="UserCountry", locationmode="country names",
                                  color="reviews", color_continuous_scale="Viridis",
                                  title="Where do visitors come from? (reviews per country)"), width="stretch")

    reg = summarise(df.dropna(subset=["UserRegion"]), ["UserContinent", "UserRegion"])
    st.plotly_chart(px.treemap(reg, path=["UserContinent", "UserRegion"], values="reviews",
                               color="avg_rating", color_continuous_scale="RdYlGn", range_color=[3.5, 4.8],
                               title="Visitor regions (size = reviews, colour = avg rating)"), width="stretch")

    dom = df.SameCountry.value_counts().reset_index()
    dom.columns = ["Visitor type", "Reviews"]
    dm = summarise(df, "SameCountry")
    a, b = st.columns(2)
    a.plotly_chart(px.pie(dom, names="Visitor type", values="Reviews", title="Domestic (Indonesian) vs international visitors", hole=.4), width="stretch")
    b.plotly_chart(px.bar(dm, x="SameCountry", y="avg_rating", range_y=[1, 5], text_auto=".2f", title="Average rating: domestic vs international"), width="stretch")

    st.subheader("Which continents visit which areas?")
    ct = pd.crosstab(df.UserContinent, df.AttractionArea, normalize="index").round(3) * 100
    st.plotly_chart(px.imshow(ct, text_auto=".0f", color_continuous_scale="Blues", aspect="auto",
                              labels=dict(color="% of continent's reviews")), width="stretch")

# ----------------------------------------------------------------------------- 4 time
elif page.startswith("4"):
    st.title("📅 Time Trends")
    yr = summarise(df, "VisitYear")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(yr, x="VisitYear", y="reviews", title="Reviews per year"), width="stretch")
    b.plotly_chart(px.line(yr, x="VisitYear", y="avg_rating", markers=True, range_y=[3.5, 5], title="Average rating per year"), width="stretch")
    st.caption("Reviews rise until 2016, fall after 2017 and collapse in 2020-2021 (COVID-19 travel restrictions).")

    mo = summarise(df, ["VisitMonth", "MonthName"]).sort_values("VisitMonth")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(mo, x="MonthName", y="reviews", category_orders={"MonthName": MONTHS}, title="Reviews by month (seasonality)"), width="stretch")
    b.plotly_chart(px.line(mo, x="MonthName", y="avg_rating", markers=True, category_orders={"MonthName": MONTHS},
                           range_y=[3.5, 5], title="Average rating by month"), width="stretch")

    se = summarise(df, "Season")
    a, b = st.columns(2)
    a.plotly_chart(px.bar(se, x="Season", y="reviews", color="Season", title="Reviews by season (northern-hemisphere definition)"), width="stretch")
    b.plotly_chart(px.bar(se, x="Season", y="avg_rating", range_y=[1, 5], text_auto=".2f", title="Average rating by season"), width="stretch")

    hm = df.pivot_table(index="VisitYear", columns="MonthName", values="Rating", aggfunc="size").reindex(columns=MONTHS)
    st.plotly_chart(px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd", title="Reviews: year × month heat-map",
                              labels=dict(color="Reviews")), width="stretch")

    ts = df.groupby("Date").size().reset_index(name="Reviews")
    st.plotly_chart(px.line(ts, x="Date", y="Reviews", title="Monthly review volume timeline"), width="stretch")

    st.subheader("Seasonality by visitor continent")
    pm = df.pivot_table(index="UserContinent", columns="MonthName", values="Rating", aggfunc="size").reindex(columns=MONTHS)
    pm = pm.div(pm.sum(axis=1), axis=0) * 100
    st.plotly_chart(px.imshow(pm, text_auto=".0f", aspect="auto", color_continuous_scale="Purples",
                              labels=dict(color="% of continent's visits")), width="stretch")

# ----------------------------------------------------------------------------- 5 mode
elif page.startswith("5"):
    st.title("👨‍👩‍👧 Visit Mode (travel group)")
    md = summarise(df, "VisitMode")
    a, b = st.columns(2)
    a.plotly_chart(px.pie(md, names="VisitMode", values="reviews", hole=.4, title="Share of reviews by visit mode"), width="stretch")
    b.plotly_chart(px.bar(md, x="VisitMode", y="avg_rating", range_y=[1, 5], text_auto=".2f", title="Average rating by visit mode"), width="stretch")

    st.plotly_chart(px.box(df, x="VisitMode", y="Rating", category_orders={"VisitMode": MODE_ORDER}, title="Rating spread by visit mode"), width="stretch")

    t = pd.crosstab(df.AttractionType, df.VisitMode, normalize="columns").round(3) * 100
    st.plotly_chart(px.imshow(t, text_auto=".0f", aspect="auto", color_continuous_scale="Blues",
                              title="What does each travel group like? (% of the group's reviews by attraction type)"), width="stretch")

    t2 = pd.crosstab(df.UserContinent, df.VisitMode, normalize="index").round(3) * 100
    st.plotly_chart(px.imshow(t2, text_auto=".0f", aspect="auto", color_continuous_scale="Greens",
                              title="Travel group by visitor continent (% of the continent's reviews)"), width="stretch")

    t3 = df.pivot_table(index="AttractionArea", columns="VisitMode", values="Rating", aggfunc="mean").round(2)
    st.plotly_chart(px.imshow(t3, text_auto=True, aspect="auto", color_continuous_scale="RdYlGn", zmin=3.5, zmax=5,
                              title="Average rating: area × visit mode"), width="stretch")

    mo = df.groupby(["MonthName", "VisitMode"]).size().reset_index(name="Reviews")
    st.plotly_chart(px.bar(mo, x="MonthName", y="Reviews", color="VisitMode", category_orders={"MonthName": MONTHS, "VisitMode": MODE_ORDER},
                           title="Monthly visits split by travel group"), width="stretch")

# ----------------------------------------------------------------------------- 6 rating deep dive
elif page.startswith("6"):
    st.title("⭐ Rating Deep-Dive")
    sent = pd.crosstab(df.Attraction, df.Sentiment, normalize="index") * 100
    sent["reviews"] = df.Attraction.value_counts()
    sent = sent[sent.reviews >= 100].drop(columns="reviews").sort_values("Positive (4-5)")
    st.plotly_chart(px.bar(sent.reset_index().melt(id_vars="Attraction", var_name="Sentiment", value_name="%"),
                           x="%", y="Attraction", color="Sentiment", orientation="h", height=700,
                           color_discrete_map={"Positive (4-5)": "#2ca02c", "Neutral (3)": "#ffbf00", "Negative (1-2)": "#d62728"},
                           title="Sentiment mix per attraction (attractions with 100+ reviews)"), width="stretch")

    # repeat visitors
    per_user = df.groupby("UserId").agg(visits=("Rating", "size"), avg=("Rating", "mean")).reset_index()
    per_user["Group"] = np.where(per_user.visits == 1, "1 review", np.where(per_user.visits <= 3, "2-3 reviews", "4+ reviews"))
    g = per_user.groupby("Group").agg(users=("UserId", "size"), avg_rating=("avg", "mean")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.bar(g, x="Group", y="users", title="How many reviews does each visitor write?"), width="stretch")
    b.plotly_chart(px.bar(g, x="Group", y="avg_rating", range_y=[1, 5], text_auto=".2f", title="Average rating by reviewer activity"), width="stretch")

    st.subheader("Where do the low ratings (1-2 stars) come from?")
    low = df[df.Rating <= 2]
    if low.empty:
        st.info("No 1-2 star reviews in the current selection.")
    else:
        a, b, c = st.columns(3)
        la = low.Attraction.value_counts().head(8).reset_index(); la.columns = ["Attraction", "Low reviews"]
        a.plotly_chart(px.bar(la.sort_values("Low reviews"), x="Low reviews", y="Attraction", orientation="h", title="Attractions"), width="stretch")
        lm = low.VisitMode.value_counts().reset_index(); lm.columns = ["VisitMode", "Low reviews"]
        b.plotly_chart(px.pie(lm, names="VisitMode", values="Low reviews", title="Visit mode"), width="stretch")
        lc = low.UserContinent.value_counts().reset_index(); lc.columns = ["Continent", "Low reviews"]
        c.plotly_chart(px.pie(lc, names="Continent", values="Low reviews", title="Visitor continent"), width="stretch")

        rate = (df.assign(low=df.Rating <= 2).groupby("Attraction").agg(reviews=("low", "size"), low_rate=("low", "mean")))
        rate = rate[rate.reviews >= 100].sort_values("low_rate", ascending=False).head(10)
        st.plotly_chart(px.bar((rate * [1, 100]).reset_index().sort_values("low_rate"), x="low_rate", y="Attraction", orientation="h",
                               labels={"low_rate": "% of reviews that are 1-2 stars"},
                               title="Highest share of negative reviews (100+ reviews)"), width="stretch")

    st.subheader("Correlations (numeric columns)")
    num = df[["Rating", "VisitYear", "VisitMonth"]].corr().round(3)
    st.plotly_chart(px.imshow(num, text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r"), width="stretch")
    st.caption("Rating has almost no linear relationship with year or month - differences come mainly from *which attraction* and *who* is visiting.")

# ----------------------------------------------------------------------------- 7 recommender
elif page.startswith("7"):
    st.title("🧭 Rule-based Recommender (no ML)")
    st.markdown(
        "Recommendations use a **weighted (Bayesian) average rating** - a plain statistical formula "
        "`WR = v/(v+m)·R + m/(v+m)·C` where *R* = attraction's mean rating, *v* = its number of reviews, "
        "*C* = overall mean rating and *m* = minimum-reviews weight. This stops an attraction with 3 five-star "
        "reviews from beating one with 3,000 reviews at 4.6.")
    c1, c2, c3, c4 = st.columns(4)
    mode_sel = c1.selectbox("Who is travelling?", ["Any"] + MODE_ORDER)
    cont_sel = c2.selectbox("Travelling from", ["Any"] + sorted(df_all.UserContinent.unique()))
    area_sel = c3.selectbox("Area", ["Any"] + sorted(df_all.AttractionArea.unique()))
    type_sel = c4.multiselect("Attraction types", sorted(df_all.AttractionType.unique()))
    c5, c6 = st.columns(2)
    m_w = c5.slider("m = confidence weight (higher = favours well-known places)", 1, 300, 50)
    top_n = c6.slider("Number of recommendations", 3, 15, 8)

    base = df_all.copy()          # recommender ignores the sidebar filters on purpose
    if mode_sel != "Any": base = base[base.VisitMode == mode_sel]
    if cont_sel != "Any": base = base[base.UserContinent == cont_sel]
    if area_sel != "Any": base = base[base.AttractionArea == area_sel]
    if type_sel: base = base[base.AttractionType.isin(type_sel)]

    if base.empty:
        st.warning("No reviews match these choices.")
    else:
        rec = summarise(base, ["Attraction", "AttractionType", "AttractionArea"])
        rec["C"] = base.Rating.mean()
        rec["score"] = weighted_rating(rec, m_w)
        rec = rec.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
        rec.index += 1
        addr = df_all.drop_duplicates("Attraction").set_index("Attraction")["AttractionAddress"]
        rec["Address"] = rec.Attraction.map(addr)
        st.subheader(f"Top {len(rec)} for: {mode_sel} · from {cont_sel} · {area_sel}")
        st.dataframe(rec[["Attraction", "AttractionType", "AttractionArea", "reviews", "avg_rating", "score", "Address"]]
                     .rename(columns={"reviews": "Reviews", "avg_rating": "Avg rating", "score": "Weighted score"}).round(2),
                     width="stretch")
        st.plotly_chart(px.bar(rec.sort_values("score"), x="score", y="Attraction", orientation="h", color="AttractionType",
                               range_x=[max(1, rec.score.min() - .5), 5], title="Weighted score"), width="stretch")

    st.markdown("---")
    st.subheader("Similar-visitor popularity: 'visitors like you also loved ...'")
    st.caption("Pick an attraction you liked; we list the other attractions most often reviewed (rating ≥ 4) by the same visitors - simple co-occurrence counting, no model.")
    liked = st.selectbox("An attraction you enjoyed", sorted(df_all.Attraction.unique()), index=0)
    fans = df_all[(df_all.Attraction == liked) & (df_all.Rating >= 4)].UserId.unique()
    co = df_all[df_all.UserId.isin(fans) & (df_all.Attraction != liked) & (df_all.Rating >= 4)]
    if co.empty:
        st.info("No other positive reviews from the visitors of this attraction.")
    else:
        co_t = co.groupby(["Attraction", "AttractionType"]).agg(shared_visitors=("UserId", "nunique")).reset_index()
        co_t["% of fans who also liked it"] = (co_t.shared_visitors / max(len(fans), 1) * 100).round(1)
        st.dataframe(co_t.sort_values("shared_visitors", ascending=False).head(10), width="stretch", hide_index=True)
        st.caption(f"Based on {len(fans):,} visitors who rated {liked} 4-5 stars (most visitors review only one place, so overlaps are small).")

# ----------------------------------------------------------------------------- 8 explorer
else:
    st.title("🔎 Data Explorer")
    st.dataframe(df.head(2000), width="stretch", hide_index=True)
    st.caption("Showing the first 2,000 rows of the filtered data.")
    a, b = st.columns(2)
    a.download_button("⬇️ Download filtered data (CSV)", df.to_csv(index=False).encode(), "tourism_filtered.csv", "text/csv")
    b.download_button("⬇️ Download full master table (CSV)", df_all.to_csv(index=False).encode(), "tourism_master.csv", "text/csv")
    st.subheader("Summary statistics")
    st.dataframe(df.describe(include="all").T.astype(str), width="stretch")
    st.subheader("Missing values")
    mv = df_all.isna().sum()
    st.dataframe(mv[mv > 0].rename("Missing").to_frame() if mv.sum() else pd.DataFrame({"Missing": []}), width="stretch")
