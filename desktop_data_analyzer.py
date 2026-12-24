import os
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# -----------------------------------------------------------------------------
# 페이지 기본 설정
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="바탕화면 파일 자동 분석 대시보드",
    page_icon="📊",
    layout="wide",
)

st.title("📊 바탕화면 파일 자동 로드 & 분석 대시보드")
st.markdown(
    "바탕화면(Desktop)에 있는 CSV 또는 Excel 파일을 자동으로 불러와 "
    "표로 보여주고, 기초 통계 분석 및 시각화를 제공합니다."
)

# -----------------------------------------------------------------------------
# 바탕화면 경로 탐색 및 파일 목록 가져오기
# -----------------------------------------------------------------------------
def get_desktop_path() -> Path:
    """운영체제(Windows/macOS/Linux) 및 OneDrive 바탕화면 경로를 자동 탐색합니다."""
    home = Path.home()
    candidates = [
        home / "Desktop",
        home / "바탕 화면",
        home / "OneDrive" / "Desktop",
        home / "OneDrive" / "바탕 화면",
    ]
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return home


def list_data_files(folder: Path) -> list[Path]:
    """폴더 내 CSV, XLSX, XLS 파일을 최신 수정일 순으로 반환합니다."""
    extensions = {".csv", ".xlsx", ".xls"}
    files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in extensions and not f.name.startswith("~$")
    ]
    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return files


@st.cache_data(show_spinner=False)
def load_dataframe(file_path: str, file_mtime: float, sheet_name: str | None = None) -> pd.DataFrame:
    """파일 확장자에 맞춰 DataFrame으로 로드합니다. (인코딩 자동 처리)"""
    ext = Path(file_path).suffix.lower()
    if ext == ".csv":
        for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
            try:
                return pd.read_csv(file_path, encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(file_path, encoding="utf-8", errors="replace")
    elif ext in {".xlsx", ".xls"}:
        return pd.read_excel(file_path, sheet_name=sheet_name or 0)
    else:
        raise ValueError(f"지원하지 않는 파일 형식입니다: {ext}")


# -----------------------------------------------------------------------------
# 사이드바: 바탕화면 파일 자동 스캔 및 선택
# -----------------------------------------------------------------------------
st.sidebar.header("📁 데이터 소스 설정")
default_desktop = get_desktop_path()
folder_input = st.sidebar.text_input("탐색할 폴더 경로", value=str(default_desktop))
target_folder = Path(folder_input)

if not target_folder.exists():
    st.error(f"지정한 폴더를 찾을 수 없습니다: `{target_folder}`")
    st.stop()

data_files = list_data_files(target_folder)

df = None
source_name = ""

if data_files:
    file_options = {f.name: f for f in data_files}
    selected_name = st.sidebar.selectbox(
        "바탕화면에서 발견된 파일 (최신순)",
        options=list(file_options.keys()),
        index=0,
    )
    selected_file = file_options[selected_name]
    source_name = selected_file.name

    sheet_name = None
    if selected_file.suffix.lower() in {".xlsx", ".xls"}:
        try:
            excel_obj = pd.ExcelFile(selected_file)
            if len(excel_obj.sheet_names) > 1:
                sheet_name = st.sidebar.selectbox("시트 선택", options=excel_obj.sheet_names)
            else:
                sheet_name = excel_obj.sheet_names[0]
        except Exception as e:
            st.error(f"엑셀 시트 정보를 읽는 중 오류가 발생했습니다: {e}")
            st.stop()

    try:
        df = load_dataframe(str(selected_file), selected_file.stat().st_mtime, sheet_name)
    except Exception as e:
        st.error(f"파일을 불러오는 중 오류가 발생했습니다: {e}")
        st.stop()
else:
    st.sidebar.warning("바탕화면에 CSV / Excel 파일이 없습니다.")
    uploaded_file = st.sidebar.file_uploader(
        "직접 파일 업로드 (대체 옵션)", type=["csv", "xlsx", "xls"]
    )
    if uploaded_file is not None:
        source_name = uploaded_file.name
        if uploaded_file.name.lower().endswith(".csv"):
            try:
                df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="cp949")
        else:
            df = pd.read_excel(uploaded_file)

if df is None:
    st.info("바탕화면에 CSV 또는 Excel 파일을 저장한 뒤 새로고침하거나, 왼쪽 사이드바에서 직접 업로드해 주세요.")
    st.stop()

# -----------------------------------------------------------------------------
# 상단 요약 지표 (KPI)
# -----------------------------------------------------------------------------
st.subheader(f"📄 현재 파일: `{source_name}`")
col1, col2, col3, col4 = st.columns(4)
col1.metric("전체 행 수", f"{df.shape[0]:,}")
col2.metric("전체 열 수", f"{df.shape[1]:,}")
col3.metric("결측치 수", f"{int(df.isna().sum().sum()):,}")
col4.metric("중복 행 수", f"{int(df.duplicated().sum()):,}")

# -----------------------------------------------------------------------------
# 탭 구성: 데이터 표 / 자동 분석 / 차트 시각화
# -----------------------------------------------------------------------------
tab_table, tab_analysis, tab_chart = st.tabs(["📋 데이터 표", "🔍 자동 분석", "📈 차트 시각화"])

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

# ---- 탭 1: 데이터 표 ----
with tab_table:
    st.markdown("#### 원본 데이터 미리보기 및 필터링")
    search_query = st.text_input("키워드 검색 (전체 컬럼 대상)", "")
    display_df = df.copy()
    if search_query:
        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(search_query, case=False, na=False)
        ).any(axis=1)
        display_df = display_df[mask]
        st.caption(f"검색 결과: {len(display_df):,}건")

    st.dataframe(display_df, use_container_width=True, height=450)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="현재 표를 CSV로 다운로드",
        data=csv_bytes,
        file_name=f"filtered_{Path(source_name).stem}.csv",
        mime="text/csv",
    )

# ---- 탭 2: 자동 분석 ----
with tab_analysis:
    st.markdown("#### 1. 컬럼별 데이터 정보 및 결측치 현황")
    info_df = pd.DataFrame({
        "데이터 타입": df.dtypes.astype(str),
        "결측치 수": df.isna().sum(),
        "결측치 비율(%)": (df.isna().mean() * 100).round(2),
        "고유값 수": df.nunique(dropna=True),
    })
    st.dataframe(info_df, use_container_width=True)

    if numeric_cols:
        st.markdown("#### 2. 수치형 컬럼 기초 통계량")
        st.dataframe(df[numeric_cols].describe().T.round(3), use_container_width=True)

    if cat_cols:
        st.markdown("#### 3. 범주형 컬럼 요약")
        selected_cat = st.selectbox("확인할 범주형 컬럼 선택", options=cat_cols)
        vc = df[selected_cat].value_counts(dropna=False).reset_index()
        vc.columns = [selected_cat, "빈도수"]
        vc["비율(%)"] = (vc["빈도수"] / len(df) * 100).round(2)
        st.dataframe(vc.head(20), use_container_width=True)

# ---- 탭 3: 차트 시각화 ----
with tab_chart:
    st.markdown("#### 인터랙티브 차트 생성")
    chart_type = st.selectbox(
        "차트 유형 선택",
        ["막대 차트 (Bar)", "선 차트 (Line)", "산점도 (Scatter)", "히스토그램 (Histogram)", "박스플롯 (Box)", "상관관계 히트맵 (Heatmap)"],
    )

    if chart_type == "상관관계 히트맵 (Heatmap)":
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            fig = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title="수치형 변수 간 상관관계 히트맵",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("상관관계 히트맵을 그리려면 수치형 컬럼이 최소 2개 이상 필요합니다.")

    elif chart_type == "히스토그램 (Histogram)":
        if numeric_cols:
            col_x = st.selectbox("컬럼 선택", numeric_cols)
            bins = st.slider("구간(Bins) 수", min_value=5, max_value=100, value=30)
            fig = px.histogram(df, x=col_x, nbins=bins, title=f"{col_x} 분포 (히스토그램)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("수치형 컬럼이 없습니다.")

    elif chart_type == "박스플롯 (Box)":
        if numeric_cols:
            col_y = st.selectbox("Y축 (수치형)", numeric_cols)
            col_x = st.selectbox("X축 그룹 (선택 사항)", ["없음"] + cat_cols)
            if col_x == "없음":
                fig = px.box(df, y=col_y, title=f"{col_y} 박스플롯")
            else:
                fig = px.box(df, x=col_x, y=col_y, color=col_x, title=f"{col_x}별 {col_y} 분포")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("수치형 컬럼이 없습니다.")

    elif chart_type in {"막대 차트 (Bar)", "선 차트 (Line)"}:
        col_x = st.selectbox("X축 컬럼", df.columns.tolist())
        if numeric_cols:
            col_y = st.selectbox("Y축 컬럼 (수치형)", numeric_cols)
            agg_fn = st.selectbox("집계 방식", ["원본", "합계(sum)", "평균(mean)", "개수(count)"])
            plot_df = df[[col_x, col_y]].dropna()
            if agg_fn == "합계(sum)":
                plot_df = plot_df.groupby(col_x, as_index=False)[col_y].sum()
            elif agg_fn == "평균(mean)":
                plot_df = plot_df.groupby(col_x, as_index=False)[col_y].mean()
            elif agg_fn == "개수(count)":
                plot_df = plot_df.groupby(col_x, as_index=False)[col_y].count()

            if chart_type == "막대 차트 (Bar)":
                fig = px.bar(plot_df.head(50), x=col_x, y=col_y, title=f"{col_x} vs {col_y} ({agg_fn})")
            else:
                fig = px.line(plot_df, x=col_x, y=col_y, markers=True, title=f"{col_x} vs {col_y} ({agg_fn})")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("수치형 컬럼이 없어 Y축을 지정할 수 없습니다.")

    elif chart_type == "산점도 (Scatter)":
        if len(numeric_cols) >= 2:
            col_x = st.selectbox("X축 (수치형)", numeric_cols, index=0)
            col_y = st.selectbox("Y축 (수치형)", numeric_cols, index=1)
            color_col = st.selectbox("색상 구분 (선택 사항)", ["없음"] + cat_cols)
            fig = px.scatter(
                df,
                x=col_x,
                y=col_y,
                color=None if color_col == "없음" else color_col,
                title=f"{col_x} vs {col_y} 산점도",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("산점도를 그리려면 수치형 컬럼이 최소 2개 이상 필요합니다.")
