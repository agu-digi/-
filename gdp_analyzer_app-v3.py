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
    "표 조회, 기초 통계, 국가별 순위, 인터랙티브 시각화 및 데이터 기반 핵심 결론을 제공합니다."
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


def build_conclusions(
    full_long: pd.DataFrame,
    flt_long: pd.DataFrame,
    yr_start: int,
    yr_end: int,
    sel_countries: list[str],
) -> list[str]:
    insights: list[str] = []

    growth_ind = next((i for i in full_long["지표"].unique() if "성장률" in i), None)
    ppp_ind = next((i for i in full_long["지표"].unique() if "국내총생산(십억 USD PPP 환산 명목)" == i), None)
    per_capita_ind = next((i for i in full_long["지표"].unique() if "1인당 국내총생산(1인당 USD PPP 환산 명목)" == i), None)

    if ppp_ind:
        latest_ppp = full_long[(full_long["지표"] == ppp_ind) & (full_long["연도"] == yr_end)].dropna(subset=["값"])
        if latest_ppp.empty:
            valid_years = full_long[full_long["지표"] == ppp_ind].dropna(subset=["값"])["연도"]
            if not valid_years.empty:
                fallback_yr = int(valid_years.max())
                latest_ppp = full_long[(full_long["지표"] == ppp_ind) & (full_long["연도"] == fallback_yr)].dropna(subset=["값"])
                yr_label = fallback_yr
            else:
                yr_label = yr_end
        else:
            yr_label = yr_end

        if not latest_ppp.empty:
            top3 = latest_ppp.sort_values("값", ascending=False).head(3)
            top3_str = ", ".join(f"**{r['국가']}** ({r['값']:,.1f}십억 달러)" for _, r in top3.iterrows())
            insights.append(f"**경제 규모 상위 국가 ({yr_label}년 명목 PPP GDP 기준):** {top3_str} 순으로 나타납니다.")

    if per_capita_ind:
        pc_sub = flt_long[flt_long["지표"] == per_capita_ind].dropna(subset=["값"])
        if not pc_sub.empty:
            latest_pc_yr = int(pc_sub["연도"].max())
            latest_pc = pc_sub[pc_sub["연도"] == latest_pc_yr].sort_values("값", ascending=False)
            if not latest_pc.empty:
                leader = latest_pc.iloc[0]
                avg_val = latest_pc["값"].mean()
                insights.append(
                    f"**선택 국가 1인당 GDP 비교 ({latest_pc_yr}년 명목 PPP 기준):** "
                    f"**{leader['국가']}**가 {leader['값']:,.0f}달러로 가장 높았으며, 선택 국가 평균은 {avg_val:,.0f}달러입니다."
                )

    if growth_ind:
        gr_sub = flt_long[flt_long["지표"] == growth_ind].dropna(subset=["값"])
        if not gr_sub.empty:
            by_country = gr_sub.groupby("국가")["값"].mean().sort_values(ascending=False)
            top_c = by_country.index[0]
            top_v = by_country.iloc[0]
            bot_c = by_country.index[-1]
            bot_v = by_country.iloc[-1]
            insights.append(
                f"**평균 GDP 성장률 ({yr_start}~{yr_end}년):** 선택 국가 중 **{top_c}**({top_v:+.2f}%)가 "
                f"가장 높은 평균 성장률을 보였고, **{bot_c}**({bot_v:+.2f}%)가 가장 낮았습니다."
            )

            min_row = gr_sub.loc[gr_sub["값"].idxmin()]
            max_row = gr_sub.loc[gr_sub["값"].idxmax()]
            insights.append(
                f"**성장률 변동 폭:** 선택 기간 중 최저 성장률은 **{min_row['국가']}**({int(min_row['연도'])}년, {min_row['값']:+.2f}%), "
                f"최고 성장률은 **{max_row['국가']}**({int(max_row['연도'])}년, {max_row['값']:+.2f}%)로 확인됩니다."
            )

    if sel_countries and "대한민국" in sel_countries and growth_ind:
        kr_gr = flt_long[(flt_long["국가"] == "대한민국") & (flt_long["지표"] == growth_ind)].dropna(subset=["값"])
        if not kr_gr.empty:
            kr_avg = kr_gr["값"].mean()
            kr_latest = kr_gr.sort_values("연도").iloc[-1]
            insights.append(
                f"**대한민국 요약:** {yr_start}~{yr_end}년 연평균 성장률은 **{kr_avg:+.2f}%**이며, "
                f"가장 최근 데이터({int(kr_latest['연도'])}년) 성장률은 **{kr_latest['값']:+.2f}%**입니다."
            )

    return insights


repo_csv_path = find_repo_csv(APP_DIR)

if repo_csv_path is None:
    st.error(
        "저장소 내에서 CSV 파일을 찾을 수 없습니다. "
        "`gdp_analyzer_app-v3.py`와 같은 폴더(또는 하위 폴더)에 "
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

tab_table, tab_analysis, tab_chart, tab_conclusion = st.tabs(
    ["📋 데이터 표", "🔍 자동 분석", "📈 차트 시각화", "📝 결론"]
)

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

with tab_conclusion:
    st.markdown("#### 핵심 분석 결론 (필터 연동 자동 생성)")
    st.info(
        f"현재 선택된 기간(**{year_range[0]}~{year_range[1]}년**)과 "
        f"국가(**{', '.join(selected_countries) if selected_countries else '전체'}**)를 기준으로 도출된 요약입니다."
    )

    conclusions = build_conclusions(
        long_df, filtered_long, year_range[0], year_range[1], selected_countries
    )
    if conclusions:
        for item in conclusions:
            st.markdown(f"- {item}")
    else:
        st.warning("선택한 조건에서 결론을 생성할 데이터가 충분하지 않습니다.")

    st.divider()
    st.markdown("#### 종합 시사점")
    st.markdown(
        """
1. **명목 규모와 1인당 지표의 차이:** 전체 GDP(명목 PPP)가 큰 국가와 1인당 GDP가 높은 국가가 다르므로, 경제력과 생활 수준을 함께 보려면 두 지표를 병행 비교해야 합니다.
2. **거시 충격 및 회복 탄력성:** 연도별 성장률 추이를 보면 글로벌 경기 둔화 시기에 동반 하락한 뒤 국가별로 회복 속도에 차이가 나타납니다.
3. **데이터 해석 시 유의사항:** 일부 비회원국 및 최근 연도는 결측치(`-`)가 존재하므로, 연도별 국가 순위나 평균 비교 시 해당 연도의 실제 집계 대상 국가 수를 함께 확인하는 것이 정확합니다.
        """
    )
