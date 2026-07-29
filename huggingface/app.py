import streamlit as st
import requests
import pandas as pd
from datetime import date

# ===== 基本配置 =====
# 改为 Hugging Face Space 上的预测接口
API_URL = "https://gangjun-airticket.hf.space/predict"  # HF Space FastAPI /predict
CSV_PATH = "Clean_Dataset.csv"  # 数据集路径（与当前前端一致）
ROWS_PER_PAGE = 6

# ===== 页面配置 & CSS（如需可替换成你原来的 CSS） =====
st.set_page_config(
    page_title="Airline Dynamic Pricing Model",
    page_icon="✈️",
    layout="wide",
)

# 这里可以放你原来的 CSS，这里留空占位
st.markdown(
    """
    <style>
    /* 在这里放你的自定义 CSS */
    </style>
    """,
    unsafe_allow_html=True,
)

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
    travel_class: str,
) -> pd.DataFrame:
    """
    根据用户选择筛选航班。
    假设 df 包含列：airline, source_city, destination_city, class 等。
    """
    mask = (
        (df["airline"] == airline)
        & (df["source_city"] == source_city)
        & (df["destination_city"] == destination_city)
        & (df["class"] == travel_class)
    )
    return df.loc[mask].copy()


def predict_price_for_rows(rows: pd.DataFrame, days_left: int) -> pd.DataFrame:
    """
    对筛选出的每一行调用 Hugging Face Space 的 /predict 接口进行价格预测。

    rows 中应包含以下列：
      airline, source_city, destination_city, departure_time,
      arrival_time, stops, class, duration
    """
    results = []

    for _, r in rows.iterrows():
        # 将本地列名映射为 HF PriceRequest 所期待的 JSON 字段名
        payload = {
            "airline": r["airline"],
            "sourcecity": r["source_city"],
            "destinationcity": r["destination_city"],
            "departuretime": r["departure_time"],
            "arrivaltime": r["arrival_time"],
            "stops": r["stops"],
            # HF 端用 class 字段（Pydantic alias 到 class_）
            "class": r["class"],
            "duration": float(r["duration"]),
            "daysleft": int(days_left),
        }

        price = None
        try:
            resp = requests.post(API_URL, json=payload, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                price = data.get("predicted_price", None)
            else:
                price = None
        except Exception as e:
            # 生产环境可以加日志，这里简单忽略错误并返回 None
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
st.markdown(
    """
    <h1 style="text-align:center;">Airline Dynamic Pricing Model</h1>
    <p style="text-align:center;color:#666;font-size:1.1rem;">
    Check the latest flight information and model-based price estimates
    </p>
    """,
    unsafe_allow_html=True,
)

# ===== 布局：上方输入，下方结果 =====
with st.container():
    # 上半部分：输入区域
    st.subheader("Flight Information")

    col_left, col_right = st.columns([1, 2])

    with col_left:
        # 选择日期
        flight_date = st.date_input(
            "Flight Date",
            value=st.session_state.flight_date,
            min_value=date.today(),
        )
        st.session_state.flight_date = flight_date
        days_left = calculate_days_left(flight_date)
        st.markdown(
            f"""
            <div style="font-size:1rem;color:#666;font-weight:500;margin-top:0.3rem;margin-bottom:1rem;">
            Days until flight: <strong>{days_left}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 表单选择
        with st.form("flight_form"):
            cola, colb = st.columns(2)

            with cola:
                airline = st.selectbox(
                    "Airline",
                    ["SpiceJet", "Vistara", "AirAsia", "Indigo", "AirIndia", "GOFIRST"],
                )
            with colb:
                travel_class = st.selectbox(
                    "Class",
                    ["Economy", "Business"],
                )

            source_city = st.selectbox(
                "Departure City",
                ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"],
            )
            destination_city = st.selectbox(
                "Destination City",
                ["Mumbai", "Delhi", "Bangalore", "Kolkata", "Hyderabad", "Chennai"],
            )

            submitted = st.form_submit_button("Predict Prices", use_container_width=True)

    with col_right:
        st.subheader("Flight Price List")

        if submitted:
            st.session_state.page = 1

            # 加载数据集
            try:
                df_raw = load_clean_dataset(CSV_PATH)
            except Exception as e:
                st.error(f"Failed to load dataset from {CSV_PATH}: {e}")
                st.stop()

            # 筛选航班
            df_flights = filter_flights(df_raw, airline, source_city, destination_city, travel_class)

            if df_flights.empty:
                st.warning("No flights found for your selection.")
                st.session_state.prediction_df = None
            else:
                with st.spinner("Predicting prices for matched flights..."):
                    df_pred = predict_price_for_rows(df_flights, days_left)

                # 添加 journey_date 列用于展示
                if "journey_date" not in df_pred.columns:
                    df_pred["journey_date"] = flight_date.strftime("%Y-%m-%d")

                # 选取需要展示的列并重命名
                display_cols = {
                    "journey_date": "Date",
                    "airline": "Airline",
                    "source_city": "From",
                    "destination_city": "To",
                    "flight": "Flight No",
                    "departure_time": "Departure Time",
                    "arrival_time": "Arrival Time",
                    "stops": "Stops",
                    "duration": "Duration (hours)",
                    "class": "Class",
                    "predicted_price": "Price",
                }

                df_show = df_pred[list(display_cols.keys())].rename(columns=display_cols)

                # 去重和排序逻辑（保留你原有的思路）
                # 例如：按 duration 选最短，再按 Price 排序等
                # 这里简单保留你原来的处理方式示意：
                df_show["_DurationNum"] = (
                    df_show["Duration (hours)"]
                    .astype(str)
                    .str.replace("h", "", regex=False)
                )
                df_show["_DurationNum"] = pd.to_numeric(
                    df_show["_DurationNum"], errors="coerce"
                )

                df_show = (
                    df_show.sort_values("_DurationNum")
                    .groupby("Flight No", as_index=False)
                    .first()
                )
                df_show = df_show.drop_duplicates(
                    subset=[
                        "Date",
                        "Airline",
                        "From",
                        "To",
                        "Flight No",
                        "Departure Time",
                        "Arrival Time",
                        "Stops",
                        "Duration (hours)",
                        "Class",
                    ]
                )
                df_show = (
                    df_show.sort_values("Price")
                    .drop(columns="_DurationNum")
                    .reset_index(drop=True)
                )

                st.session_state.prediction_df = df_show

        # 下半部分：结果展示（分页）
        if st.session_state.prediction_df is not None:
            df_show = st.session_state.prediction_df
            total_rows = len(df_show)
            total_pages = max(1, (total_rows - 1) // ROWS_PER_PAGE + 1)

            page = st.session_state.page
            page = max(1, min(page, total_pages))
            st.session_state.page = page

            page_df = get_page_df(df_show, page, ROWS_PER_PAGE)

            # 找出当前最便宜的航班
            best_row = df_show.iloc[0]
            price_val = best_row.get("Price", None)
            if price_val is None or pd.isna(price_val):
                price_int = 0
            else:
                price_int = int(round(float(price_val)))

            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                            padding:0.5rem;border-radius:12px;color:white;text-align:center;
                            box-shadow:0 6px 20px rgba(0,0,0,0.2);max-width:600px;
                            margin:0.5rem auto 1rem auto;">
                    <h1 style="margin:0;font-size:2.4rem;font-weight:bold;">{price_int}</h1>
                    <p style="margin:0.6rem 0 0 0;font-size:0.95rem;">Cheapest Flight</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.write(
                f"Showing page {page} of {total_pages} · total {total_rows} unique flights"
            )
            st.dataframe(page_df, use_container_width=True, hide_index=True)

            prev_col, _, next_col = st.columns([1, 4, 1])
            with prev_col:
                if st.button("Previous", disabled=(page == 1)):
                    st.session_state.page = page - 1
                    st.rerun()
            with next_col:
                if st.button("Next", disabled=(page == total_pages)):
                    st.session_state.page = page + 1
                    st.rerun()
        else:
            if not submitted:
                st.info("Select flight information on the left and click Predict Prices.")

# 页脚
st.markdown(
    """
    <hr/>
    <div style="text-align:center;color:#666;padding:1rem;">
        <strong>Airline Dynamic Pricing Model</strong><br/>
        <small>CleanDataset lookup · Model prediction per-flight · Paginated results</small>
    </div>
    """,
    unsafe_allow_html=True,
)

