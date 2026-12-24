from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="국가별 국내총생산(GDP) 분석 대시보드",
    page_icon="📊",
    layout="wide",
)

st.title("📊 국가별 국내총생산(GDP) 분석 대시보드")
st.markdown(
    "OECD 및 비회원국의 국내총생산(GDP) 다중 헤더 CSV 데이터를 자동으로 정제하여 "
    "표 조회, 기초 통계, 국가별 순위 및 인터랙티브 시각화를 제공합니다."
)

APP_DIR = Path(__file__).resolve().parent
TARGET_CSV = APP_DIR / "1._국내총생산_20261224144946.csv"


def find_repo_csv(base_dir: Path) -> Path | None:
    if TARGET_CSV.exists():
        return TARGET_CSV
    csv_files = sorted(base_dir.rglob("*.csv"))
    if not csv_files:
        return None
    for f in csv_files:
        if "국내총생산" in f.name:
            return f
    return csv_files[0]


def read_raw_csv(source) -> pd.DataFrame:
    for enc in ["cp949", "euc-kr", "utf-8-sig", "utf-8"]:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, header=None, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    if hasattr(source, "seek"):
        source.seek(0)
    return pd.read_csv(source, header=None, encoding="utf-8", errors="replace", dtype=str)


@st.cache_data(show_spinner=False)
def parse_gdp_data(file_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    import io

    raw = read_raw_csv(io.BytesIO(file_bytes))

    years = raw.iloc[0, 1:].ffill().astype(str).str.strip().tolist()
    indicators = raw.iloc[1, 1:].astype(str).str.strip().tolist()
    indicators = [" ".join(ind.split()) for ind in indicators]

    data = raw.iloc[2:].copy().reset_index(drop=True)
    countries = data.iloc[:, 0].astype(str).str.strip()

    records = []
    for col_idx, (yr, ind) in enumerate(zip(years, indicators), start=1):
        vals = pd.to_numeric(
            data.iloc[:, col_idx].astype(str).str.strip().replace({"-": np.nan, "": np.nan}),
            errors="coerce",
        )
        temp = pd.DataFrame({
            "국가": countries,
            "연도": int(yr) if yr.isdigit() else yr,
            "지표": ind,
            "값": vals,
        })
        records.append(temp)

    long_df = pd.concat(records, ignore_index=True)
    wide_df = long_df.pivot_table(
        index=["국가", "연도"], columns="지표", values="값", aggfunc="first"
    ).reset_index()
    wide_df.columns.name = None
    return long_df, wide_df


repo_csv_path = find_repo_csv(APP_DIR)

if repo_csv_path is None:
    st.error(
        "저장소 내에서 CSV 파일을 찾을 수 없습니다. "
        "`gdp_analyzer_app.py`와 같은 폴더(또는 하위 폴더)에 "
        "`1._국내총생산_20261224144946.csv` 파일을 넣어주세요."
    )
    st.stop()

source_name = str(repo_csv_path.relative_to(APP_DIR))
long_df, wide_df = parse_gdp_data(repo_csv_path.read_bytes())

all_countries = sorted(long_df["국가"].dropna().unique().tolist())
all_years = sorted(long_df["연도"].dropna().unique().tolist())
all_indicators = sorted(long_df["지표"].dropna().unique().tolist())

st.sidebar.header("📁 자동 로드된 데이터")
st.sidebar.success(f"`{source_name}`")

st.sidebar.header("🔎 전역 필터")
default_countries = [c for c in ["대한민국", "미국", "일본", "독일", "[비회원국]중국"] if c in all_countries]
if not default_countries:
    default_countries = all_countries[:5]

selected_countries = st.sidebar.multiselect(
    "국가 선택 (비어 있으면 전체)", options=all_countries, default=default_countries
)
year_range = st.sidebar.slider(
    "연도 범위",
    min_value=int(min(all_years)),
    max_value=int(max(all_years)),
    value=(int(min(all_years)), int(max(all_years))),
)

filtered_long = long_df[
    (long_df["연도"] >= year_range[0]) & (long_df["연도"] <= year_range[1])
]
filtered_wide = wide_df[
    (wide_df["연도"] >= year_range[0]) & (wide_df["연도"] <= year_range[1])
]

if selected_countries:
    filtered_long = filtered_long[filtered_long["국가"].isin(selected_countries)]
    filtered_wide = filtered_wide[filtered_wide["국가"].isin(selected_countries)]

st.subheader(f"📄 현재 파일: `{source_name}`")
c1, c2, c3, c4 = st.columns(4)
c1.metric("전체 국가 수", f"{len(all_countries):,}개")
c2.metric("연도 범위", f"{min(all_years)} ~ {max(all_years)}")
c3.metric("지표 수", f"{len(all_indicators):,}개")
c4.metric("결측치 수 (정제 후)", f"{int(long_df['값'].isna().sum()):,}")

tab_table, tab_analysis, tab_chart = st.tabs(["📋 데이터 표", "🔍 자동 분석", "📈 차트 시각화"])

with tab_table:
    st.markdown("#### 정제된 데이터 미리보기 및 검색")
    view_mode = st.radio("보기 형식", ["와이드 형식 (국가×연도별 지표)", "롱 형식 (국가-연도-지표-값)"], horizontal=True)
    target_df = filtered_wide if view_mode.startswith("와이드") else filtered_long

    search_query = st.text_input("키워드 검색 (전체 컬럼 대상)", "")
    display_df = target_df.copy()
    if search_query:
        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(search_query, case=False, na=False)
        ).any(axis=1)
        display_df = display_df[mask]
        st.caption(f"검색 결과: {len(display_df):,}건")

    st.dataframe(display_df, use_container_width=True, height=450)
    st.download_button(
        label="현재 표를 CSV로 다운로드",
        data=display_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"gdp_filtered_{repo_csv_path.stem}.csv",
        mime="text/csv",
    )

with tab_analysis:
    st.markdown("#### 1. 지표별 결측치 및 기초 통계량")
    numeric_cols = [c for c in wide_df.columns if c not in ["국가", "연도"]]
    info_df = pd.DataFrame({
        "데이터 타입": filtered_wide[numeric_cols].dtypes.astype(str),
        "결측치 수": filtered_wide[numeric_cols].isna().sum(),
        "결측치 비율(%)": (filtered_wide[numeric_cols].isna().mean() * 100).round(2),
    })
    st.dataframe(info_df, use_container_width=True)
    st.dataframe(filtered_wide[numeric_cols].describe().T.round(3), use_container_width=True)

    st.markdown("#### 2. 연도별 국가 순위 (전체 국가 기준)")
    col_a, col_b, col_c = st.columns([2, 1, 1])
    rank_ind = col_a.selectbox("순위 기준 지표", all_indicators, index=0)
    rank_year = col_b.selectbox("기준 연도", sorted(all_years, reverse=True), index=0)
    top_n = col_c.slider("표시할 상위 국가 수", min_value=5, max_value=len(all_countries), value=15)

    rank_df = (
        long_df[(long_df["지표"] == rank_ind) & (long_df["연도"] == rank_year)]
        .dropna(subset=["값"])
        .sort_values("값", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    rank_df.index = rank_df.index + 1
    rank_df.index.name = "순위"
    st.dataframe(rank_df[["국가", "값"]], use_container_width=True)

with tab_chart:
    st.markdown("#### 인터랙티브 차트 생성")
    chart_type = st.selectbox(
        "차트 유형 선택",
        ["선 차트 (연도별 추이)", "막대 차트 (국가별 비교)", "산점도 (지표 간 비교)", "상관관계 히트맵 (Heatmap)"],
    )
    numeric_cols = [c for c in wide_df.columns if c not in ["국가", "연도"]]

    if chart_type == "선 차트 (연도별 추이)":
        ind = st.selectbox("지표 선택", all_indicators, key="line_ind")
        plot_df = filtered_long[filtered_long["지표"] == ind].dropna(subset=["값"])
        fig = px.line(
            plot_df,
            x="연도",
            y="값",
            color="국가",
            markers=True,
            title=f"{ind} 연도별 추이",
        )
        fig.update_xaxes(dtick=1)
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "막대 차트 (국가별 비교)":
        col1, col2 = st.columns(2)
        ind = col1.selectbox("지표 선택", all_indicators, key="bar_ind")
        yr = col2.selectbox("연도 선택", sorted(all_years, reverse=True), key="bar_yr")
        plot_df = (
            filtered_long[(filtered_long["지표"] == ind) & (filtered_long["연도"] == yr)]
            .dropna(subset=["값"])
            .sort_values("값", ascending=False)
        )
        fig = px.bar(
            plot_df,
            x="국가",
            y="값",
            color="국가",
            title=f"{yr}년 국가별 {ind}",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "산점도 (지표 간 비교)":
        col1, col2, col3 = st.columns(3)
        x_ind = col1.selectbox("X축 지표", numeric_cols, index=0)
        y_ind = col2.selectbox("Y축 지표", numeric_cols, index=min(1, len(numeric_cols) - 1))
        yr = col3.selectbox("연도 선택", sorted(all_years, reverse=True), key="scat_yr")
        plot_df = wide_df[wide_df["연도"] == yr].dropna(subset=[x_ind, y_ind])
        fig = px.scatter(
            plot_df,
            x=x_ind,
            y=y_ind,
            color="국가",
            hover_name="국가",
            title=f"{yr}년 {x_ind} vs {y_ind}",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "상관관계 히트맵 (Heatmap)":
        corr = filtered_wide[numeric_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="GDP 지표 간 상관관계 히트맵",
        )
        st.plotly_chart(fig, use_container_width=True)
