import streamlit as st
import requests
import pandas as pd
from datetime import date

st.set_page_config(
    page_title="Airline Dynamic Pricing Model",
    page_icon="✈️",
    layout="wide"
    body {
        background: linear-gradient(120deg, #f8fafc 0%, #e0e7ff 100%) !important;
    }
    .main-header {
        font-size: 3.2rem;
        color: #3b82f6;
        text-align: center;
        margin-bottom: 0.2rem;
        font-family: 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', Arial, sans-serif;
        letter-spacing: 1px;
        font-weight: 800;
        text-shadow: 0 2px 12px #b6c7f7;
    }
    .group-label {
        font-size: 2rem;
        color: #6366f1;
        text-align: center;
        margin-bottom: 1.2rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .metric-card {
        background: linear-gradient(120deg, #6366f1 0%, #60a5fa 100%);
        padding: 1.2rem 1.5rem 1.1rem 1.5rem;
        border-radius: 18px;
        color: #fff;
        text-align: center;
        box-shadow: 0 8px 32px rgba(99,102,241,0.18);
        max-width: 520px;
        margin: 0.5rem auto 1.2rem auto;
        border: 2px solid #e0e7ff;
        transition: box-shadow 0.2s;
    }
    .metric-card:hover {
        box-shadow: 0 12px 40px rgba(99,102,241,0.28);
    }
    .stButton > button {
        height: 2.8em;
        border-radius: 22px;
        font-size: 1.08rem;
        font-weight: 600;
        background: linear-gradient(90deg, #6366f1 0%, #60a5fa 100%);
        color: #fff;
        border: none;
        box-shadow: 0 2px 8px rgba(99,102,241,0.10);
        transition: background 0.2s, box-shadow 0.2s;
        margin-top: 0.2rem;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #60a5fa 0%, #6366f1 100%);
        box-shadow: 0 4px 16px rgba(99,102,241,0.18);
    }
    .days-display {
        font-size: 1.08rem;
        color: #6366f1;
        font-weight: 600;
        margin-top: 0.3rem;
        margin-bottom: 1.1rem;
        letter-spacing: 0.2px;
    }
    .stDataFrame thead tr th {
        background: #6366f1 !important;
        color: #fff !important;
        font-size: 1.05rem;
        font-weight: 700;
        border-bottom: 2px solid #a5b4fc !important;
    }
    .stDataFrame tbody tr td {
        font-size: 1.01rem;
        background: #f1f5f9 !important;
        color: #222 !important;
        border-bottom: 1px solid #e0e7ff !important;
    }
    .stDataFrame tbody tr:hover td {
        background: #e0e7ff !important;
    }
    .stForm {
        background: #f1f5f9;
        border-radius: 16px;
        box-shadow: 0 2px 12px rgba(99,102,241,0.08);
        padding: 1.2rem 1.2rem 0.5rem 1.2rem;
        margin-bottom: 1.2rem;
    }
    .stSelectbox > div {
        font-size: 1.05rem;
    }
    .stSubheader {
        color: #6366f1 !important;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .stInfo, .stWarning, .stError {
        border-radius: 12px !important;
        font-size: 1.05rem !important;
    }
    .stMarkdown hr {
        border: none;
        border-top: 2px solid #e0e7ff;
        margin: 1.5rem 0 1.2rem 0;
    }
    </style>
    font-weight: 500;
    margin-top: 0.3rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ===== 基本配置 =====
API_URL = "http://localhost:8888/predict"   # FastAPI 预测接口
CSV_PATH = "Clean_Dataset.csv"              # 数据集路径
ROWS_PER_PAGE = 6 

# ===== Session State =====
if "prediction_df" not in st.session_state:
    st.session_state.prediction_df = None
if "page" not in st.session_state:
    st.session_state.page = 1
if "flight_date" not in st.session_state:
    st.session_state.flight_date = date.today()


# ===== 工具函数 =====
def calculate_days_left(flight_date: date) -> int:
    today = date.today()
    delta = flight_date - today
    return max(1, delta.days)


@st.cache_data
def load_clean_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def filter_flights(
    df: pd.DataFrame,
    airline: str,
    source_city: str,
    destination_city: str,
    travel_class: str
) -> pd.DataFrame:
    mask = (
        (df["airline"] == airline) &
        (df["source_city"] == source_city) &
        (df["destination_city"] == destination_city) &
        (df["class"] == travel_class)
    )
    return df.loc[mask].copy()


def predict_price_for_rows(rows: pd.DataFrame, days_left: int) -> pd.DataFrame:
    """
    对筛选出的每一行调用后端 /predict 接口进行价格预测。
    假设 rows 中含有：
        airline, source_city, destination_city,
        departure_time, arrival_time, stops, class, duration
    """
    results = []

    for _, r in rows.iterrows():
        payload = {
            "airline": r["airline"],
            "source_city": r["source_city"],
            "destination_city": r["destination_city"],
            "departure_time": r["departure_time"],
            "arrival_time": r["arrival_time"],
            "stops": r["stops"],
            "class_": r["class"],
            "duration": float(r["duration"]),
            "days_left": int(days_left),
        }
        try:
            resp = requests.post(API_URL, json=payload, timeout=5)
            if resp.status_code == 200:
                price = resp.json().get("predicted_price", None)
            else:
                price = None
        except Exception:
            price = None

        results.append(price)

    rows = rows.copy()
    rows["predicted_price"] = results
    return rows


def get_page_df(df: pd.DataFrame, page: int, rows_per_page: int = ROWS_PER_PAGE) -> pd.DataFrame:
    start = (page - 1) * rows_per_page
    end = start + rows_per_page
    return df.iloc[start:end]


# ===== 页面标题 =====
st.markdown('<h1 class="main-header">✈️ Airline Dynamic Pricing Model</h1>', unsafe_allow_html=True)
st.markdown('<p class="group-label">By Group 3</p>', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align: center; color: #666; font-size: 1.1rem;">'
    'Powered by Linear Regression (R² = 0.9052) | 300K+ flight records'
    '</p>',
    unsafe_allow_html=True
)

# ===== 布局 =====
col1, col2 = st.columns([1.1, 2], gap="large")

# === 左侧：输入 ===
with col1:
    st.subheader("Flight Information")

    # 日期输入 + 天数显示
    flight_date = st.date_input(
        "Flight Date",
        value=st.session_state.flight_date,
        min_value=date.today(),
        help="Select your intended flight date."
    )
    st.session_state.flight_date = flight_date
    days_left = calculate_days_left(flight_date)
    st.markdown(
        f'<div class="days-display">🗓️ <strong>{days_left}</strong> days until flight</div>',
        unsafe_allow_html=True
    )

    with st.form("flight_form"):
        col_a, col_b = st.columns(2, gap="small")
        with col_a:
            airline = st.selectbox(
                "Airline",
                ["SpiceJet", "Vistara", "AirAsia", "Indigo", "AirIndia", "GOFIRST"],
                help="Choose your airline."
            )
        with col_b:
            travel_class = st.selectbox("Class", ["Economy", "Business"], help="Select travel class.")

        source_city = st.selectbox(
            "Departure City",
            ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"],
            help="Choose your departure city."
        )
        destination_city = st.selectbox(
            "Destination City",
            ["Mumbai", "Delhi", "Bangalore", "Kolkata", "Hyderabad", "Chennai"],
            help="Choose your destination city."
        )

        submitted = st.form_submit_button("🚀 Predict Prices", use_container_width=True)

# === 右侧：结果 ===
with col2:
    st.subheader("Flight Price List")

    if submitted:
        # 每次新查询重置页码
        st.session_state.page = 1

        # 1. 加载数据
        try:
            df_raw = load_clean_dataset(CSV_PATH)
        except Exception as e:
            st.error(f"Failed to load Clean_Dataset.csv: {e}")
            st.stop()

        # 2. 按用户输入过滤
        df_flights = filter_flights(df_raw, airline, source_city, destination_city, travel_class)

        if df_flights.empty:
            st.warning("No flights found for your selection.")
            st.session_state.prediction_df = None
        else:
            # 3. 计算预测价格
            with st.spinner("Predicting prices for matched flights..."):
                df_pred = predict_price_for_rows(df_flights, days_left)

            # 如果没有 journey_date 列，用前端选择的日期补一列
            if "journey_date" not in df_pred.columns:
                df_pred["journey_date"] = flight_date.strftime("%Y-%m-%d")

            # 选取需要展示的列（按你数据实际列名适配）
            display_cols = {
                "journey_date": "Date",
                "airline": "Airline",
                "source_city": "From",
                "destination_city": "To",
                "flight": "Flight No",            # 航班号列，注意和 CSV 对应
                "departure_time": "Departure Time",
                "arrival_time": "Arrival Time",
                "stops": "Stops",
                "duration": "Duration (hours)",
                "class": "Class",
                "predicted_price": "Price",
            }

            df_show = df_pred[list(display_cols.keys())].rename(columns=display_cols)

            # ===== 去重增强逻辑 =====
            # 1）处理 Duration 为可排序数值列
            # 如果本来就是数值，这里也成立
            df_show["Duration_num"] = df_show["Duration (hours)"].astype(str).str.replace("h", "", regex=False)
            df_show["Duration_num"] = pd.to_numeric(df_show["Duration_num"], errors="coerce")

            # 2）对每个 Flight No 保留 duration 最小的记录
            df_show = (
                df_show.sort_values("Duration_num")
                       .groupby("Flight No", as_index=False)
                       .first()
            )

            # 3）在此基础上再次做全字段去重（防止其他维度完全重复）
            df_show = df_show.drop_duplicates(
                subset=[
                    "Date", "Airline", "From", "To", "Flight No",
                    "Departure Time", "Arrival Time", "Stops", "Duration (hours)", "Class"
                ]
            )

            # 4）按价格排序，删除辅助列
            df_show = (
                df_show.sort_values("Price")
                       .drop(columns=["Duration_num"])
                       .reset_index(drop=True)
            )

            st.session_state.prediction_df = df_show

    # 有数据时分页展示
    if st.session_state.prediction_df is not None:
        df_show = st.session_state.prediction_df
        total_rows = len(df_show)
        total_pages = max(1, (total_rows + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE)

        page = st.session_state.page
        page = max(1, min(page, total_pages))
        st.session_state.page = page

        page_df = get_page_df(df_show, page, ROWS_PER_PAGE)

        # Cheapest Flight 卡片（使用全局最便宜的一条）
        best_row = df_show.iloc[0]
        st.markdown(
            f'''<div class="metric-card">
                <h1 style="margin:0; font-size:2.6rem; font-weight:900; letter-spacing:1px;">¥{int(best_row['Price'])}</h1>
                <p style="margin:0.7rem 0 0 0; font-size:1.08rem; font-weight:600; letter-spacing:0.5px;">🌟 Cheapest Flight</p>
            </div>''',
            unsafe_allow_html=True
        )

        st.markdown(f"<div style='color:#6366f1; font-size:1.08rem; font-weight:600; margin-bottom:0.5rem;'>Showing page <b>{page}</b> of <b>{total_pages}</b> (<b>{total_rows}</b> unique flights)</div>", unsafe_allow_html=True)
        st.dataframe(
            page_df,
            use_container_width=True,
            hide_index=True,
            column_order=None,
        )

        # 翻页按钮美化
        prev_col, mid_col, next_col = st.columns([1, 4, 1])
        with prev_col:
            if st.button("⬅️ Previous", disabled=(page <= 1)):
                st.session_state.page = page - 1
                st.rerun()
        with next_col:
            if st.button("Next ➡️", disabled=(page >= total_pages)):
                st.session_state.page = page + 1
                st.rerun()
    else:
        if not submitted:
            st.info("Select flight information on the left and click **Predict Prices**.")

# Footer
st.markdown("---")
st.markdown(
    '''<div style="text-align: center; color: #6366f1; padding: 1.1rem 0 0.5rem 0; font-size:1.08rem;">
        <strong style="font-size:1.13rem;">✈️ Airline Dynamic Pricing Model v4.2</strong><br>
        <span style="color:#64748b; font-size:0.98rem;">Clean_Dataset lookup → Model prediction → per-flight shortest duration → de-duplicated, paginated results</span>
    </div>''',
    unsafe_allow_html=True
)

