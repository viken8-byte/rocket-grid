import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
from datetime import datetime, date
import json
import os

# 일반 모드로 Appearance 설정
st.set_page_config(page_title="중심주가 모드 전환 백테스트", page_icon="📈")

PARAMS_FILE = "params.json"

# -----------------------------
# 데이터 유틸
# -----------------------------
@st.cache_data(show_spinner=False)
def load_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)
    df = df[['Close']].rename(columns={'Close': 'close'})
    return df

def nearest_on_or_before(idx: pd.DatetimeIndex, target: pd.Timestamp) -> pd.Timestamp:
    pos = idx.searchsorted(target, side="right") - 1
    if pos < 0:
        pos = 0
    return idx[pos]

# -----------------------------
# 모드 판정(중심주가 전용)
# -----------------------------
def decide_mode_by_center_price(ref_close: float, base_close: float,
                                bottom_pct: float, top_pct: float) -> str:
    dev = (ref_close / base_close - 1.0) * 100.0
    if dev <= bottom_pct:
        return "바닥"
    elif dev >= top_pct:
        return "천장"
    else:
        return "중간"

# -----------------------------
# 파라미터 세트 저장/불러오기/삭제
# -----------------------------
def save_params_set(set_name, params, filename=PARAMS_FILE):
    if os.path.exists(filename):
        with open(filename, "r") as f:
            all_sets = json.load(f)
    else:
        all_sets = {}
    all_sets[set_name] = params
    with open(filename, "w") as f:
        json.dump(all_sets, f)

def load_params_set(set_name, filename=PARAMS_FILE):
    if not os.path.exists(filename):
        return None
    with open(filename, "r") as f:
        all_sets = json.load(f)
    return all_sets.get(set_name, None)

def get_params_set_names(filename=PARAMS_FILE):
    if not os.path.exists(filename):
        return []
    with open(filename, "r") as f:
        all_sets = json.load(f)
    return list(all_sets.keys())

def delete_params_set(set_name, filename=PARAMS_FILE):
    if not os.path.exists(filename):
        return
    with open(filename, "r") as f:
        all_sets = json.load(f)
    if set_name in all_sets:
        del all_sets[set_name]
        with open(filename, "w") as f:
            json.dump(all_sets, f)

def set_params_to_session(params, prefix):
    st.session_state[f"{prefix}_n"] = len(params["tiers"])
    for i, tw in enumerate(params["tiers"]):
        st.session_state[f"{prefix}_tw_{i+1}"] = tw * 100
    st.session_state[f"{prefix}_buy_th"] = params["buy_threshold"]
    st.session_state[f"{prefix}_sell"] = params["sell_gain"]
    st.session_state[f"{prefix}_cut"] = params["cut_days"]

# -----------------------------
# 불러오기 처리 (session_state에만 값 저장, 위젯 생성 전에만 가능)
if "load_triggered" in st.session_state and st.session_state["load_triggered"]:
    loaded = load_params_set(st.session_state["load_set_name"])
    if loaded:
        set_params_to_session(loaded["바닥"], "바닥")
        set_params_to_session(loaded["중간"], "중간")
        set_params_to_session(loaded["천장"], "천장")
    st.session_state["load_triggered"] = False
    st.rerun()

# -----------------------------
# 백테스트 로직 (티어별 개별 매수/매도/손절, 싸이클별 재투자, 매도/손절날 매수 옵션)
# -----------------------------
def backtest_center_mode(
    price_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    base_ts: pd.Timestamp,
    bottom_pct: float,
    top_pct: float,
    initial_cash: float,
    mode_params: dict,
    buy_on_sell_day: bool,
    buy_on_cut_day: bool
):
    df = price_df.join(ref_df, how="inner", lsuffix="", rsuffix="_ref")
    df = df.dropna().copy()
    if df.empty:
        return None, None, None

    if base_ts not in df.index:
        base_ts = nearest_on_or_before(df.index, base_ts)
    base_close_ref = float(df.loc[base_ts, "close_ref"])

    cash = float(initial_cash)
    equity_curve = []
    trades = []
    cycles = []

    # 티어별 포지션 관리 (싸이클별 시드 관리)
    tier_positions = []
    for mode_label in ["바닥", "중간", "천장"]:
        tiers = mode_params[mode_label]["tiers"]
        for i, tw in enumerate(tiers):
            tier_positions.append({
                "mode": mode_label,
                "tier_idx": i,
                "weight": tw,
                "qty": 0.0,
                "avg_price": 0.0,
                "entry_date": None,
                "holding_days": 0,
                "active": False,
                "cycle_cash": initial_cash * tw  # 싸이클별 시드
            })

    for i, (ts, row) in enumerate(df.iterrows()):
        close = float(row["close"])
        ref_close = float(row["close_ref"])
        mode = decide_mode_by_center_price(ref_close, base_close_ref, bottom_pct, top_pct)
        p = mode_params[mode]
        tiers = p["tiers"]
        buy_th = float(p["buy_threshold"])
        sell_gain = float(p["sell_gain"])
        cut_days = int(p["cut_days"])

        day_chg = 0.0 if i == 0 else (close / float(df["close"].iloc[i-1]) - 1.0) * 100.0

        # 티어별 매수/매도/손절 처리
        for pos in tier_positions:
            # 현재 모드와 티어만 활성화
            if pos["mode"] != mode or pos["tier_idx"] >= len(tiers):
                continue

            # 매수: 아직 진입 안 했고, day_chg <= buy_th, 싸이클 시드가 있을 때만
            if not pos["active"] and day_chg <= buy_th and pos["cycle_cash"] > 0:
                order_cash = pos["cycle_cash"]
                if order_cash > 0:
                    buy_qty = order_cash / close
                    pos["qty"] = buy_qty
                    pos["avg_price"] = close
                    pos["entry_date"] = ts.date()
                    pos["holding_days"] = 1
                    pos["active"] = True
                    cash -= order_cash
                    trades.append({
                        "date": ts,
                        "type": "BUY",
                        "price": close,
                        "qty": buy_qty,
                        "mode": mode,
                        "tier": pos["tier_idx"] + 1
                    })
                    pos["cycle_cash"] = 0  # 싸이클 시작 후 시드 소진
                    break

            # 매도/손절: 이미 진입했고, 조건 충족 시 청산
            if pos["active"]:
                gain_pct = (close / pos["avg_price"] - 1.0) * 100.0
                pos["holding_days"] = (ts.date() - pos["entry_date"]).days + 1
                do_sell = False
                reason = None
                if gain_pct >= sell_gain:
                    do_sell = True
                    reason = "익절"
                elif pos["holding_days"] >= cut_days:
                    do_sell = True
                    reason = "손절일"
                if do_sell:
                    sell_cash = pos["qty"] * close
                    cash += sell_cash
                    pnl = (close - pos["avg_price"]) * pos["qty"]
                    trades.append({
                        "date": ts,
                        "type": "SELL",
                        "price": close,
                        "qty": pos["qty"],
                        "mode": mode,
                        "tier": pos["tier_idx"] + 1,
                        "reason": reason
                    })
                    cycles.append({
                        "exit_date": ts,
                        "pnl": pnl
                    })
                    # 싸이클 종료 후, 시드+실현수익을 싸이클 시드로 복원
                    pos["cycle_cash"] = sell_cash
                    pos["qty"] = 0.0
                    pos["avg_price"] = 0.0
                    pos["entry_date"] = None
                    pos["holding_days"] = 0
                    pos["active"] = False

                    # 옵션: 매도날/손절날 즉시 재진입
                    if (reason == "익절" and buy_on_sell_day) or (reason == "손절일" and buy_on_cut_day):
                        if pos["cycle_cash"] > 0 and day_chg <= buy_th:
                            order_cash = pos["cycle_cash"]
                            buy_qty = order_cash / close
                            pos["qty"] = buy_qty
                            pos["avg_price"] = close
                            pos["entry_date"] = ts.date()
                            pos["holding_days"] = 1
                            pos["active"] = True
                            cash -= order_cash
                            trades.append({
                                "date": ts,
                                "type": "BUY",
                                "price": close,
                                "qty": buy_qty,
                                "mode": mode,
                                "tier": pos["tier_idx"] + 1,
                                "reentry": reason
                            })
                            pos["cycle_cash"] = 0

                print(trades[-1])

        # 자산 계산 (모든 티어의 보유 주식 합산)
        total_qty = sum(pos["qty"] for pos in tier_positions)
        equity = cash + total_qty * close
        equity_curve.append({"date": ts, "equity": equity, "mode": mode, "close": close})

    eq_df = pd.DataFrame(equity_curve).set_index("date")
    total_return = (eq_df["equity"].iloc[-1] / initial_cash - 1.0) * 100.0
    n_days = (eq_df.index[-1] - eq_df.index[0]).days
    cagr = ((eq_df["equity"].iloc[-1] / initial_cash) ** (1 / (n_days / 365.25)) - 1.0) * 100.0 if n_days > 0 else 0.0
    roll_max = eq_df["equity"].cummax()
    dd = eq_df["equity"] / roll_max - 1.0
    mdd = dd.min() * 100.0 if not dd.empty else 0.0
    realized = sum(c["pnl"] for c in cycles)
    wins = sum(1 for c in cycles if c["pnl"] > 0)
    total_cycles = len(cycles)
    win_rate = (wins / total_cycles * 100.0) if total_cycles > 0 else 0.0

    results = {
        "총자산": eq_df["equity"].iloc[-1],
        "수익률": total_return,
        "CAGR": cagr,
        "MDD": mdd,
        "누적실현": realized,
        "승률": win_rate,
        "사이클수": total_cycles
    }

    trades_df = pd.DataFrame(trades)
    return eq_df, trades_df, results

# -----------------------------
# UI: 입력 영역
# -----------------------------
st.markdown("## 투자 정보 입력")
c1, c2, c3, c4 = st.columns(4)
with c1:
    ticker = st.text_input("투자 종목", value="SOXL")
with c2:
    start = st.date_input("시작일", value=date(2020, 1, 1))
with c3:
    end = st.date_input("종료일", value=date.today())
with c4:
    initial_cash = st.number_input("최초 원금", value=10000.0, step=100.0, min_value=100.0)

st.markdown("---")
st.markdown("## 스위치 세팅 (중심주가 전용)")
s1, s2, s3, s4 = st.columns(4)
with s1:
    ref_ticker = st.text_input("중심가격 종목", value="SOXX")
with s2:
    bottom_pct = st.number_input("바닥 범위(%)", value=-15.0, step=0.5)
with s3:
    top_pct = st.number_input("천장 범위(%)", value=15.0, step=0.5)
with s4:
    base_date = st.date_input("중심 기준일", value=start)

st.markdown("---")
st.markdown("## 모드별 파라미터")

def mode_block(label, default_tiers):
    st.markdown(f"#### {label} 모드")
    with st.expander("티어 설정", expanded=True):
        n_tiers = st.session_state.get(f"{label}_n", len(default_tiers))
        n_tiers = st.number_input(f"{label} 티어 수", min_value=1, max_value=10, value=n_tiers, key=f"{label}_n")
        tier_weights = []
        for i in range(n_tiers):
            tier_key = f"{label}_tw_{i+1}"
            dv = default_tiers[i] if i < len(default_tiers) else 0.0
            tw_val = st.session_state.get(tier_key, dv)
            tw = st.number_input(f"{label} T{i+1} 비중(%)", min_value=0.0, max_value=100.0, value=float(tw_val), step=0.01, key=tier_key)
            tier_weights.append(tw / 100.0)
        total_w = sum(tier_weights)
        if abs(total_w - 1.0) > 0.01:
            st.warning(f"{label}: 티어 비중 합계가 100%가 아닙니다. 현재 합계={total_w*100:.2f}%")
    with st.expander("매수/매도/손절 기준", expanded=True):
        buy_th = st.number_input(f"{label} 매수 기준(%)", value=st.session_state.get(f"{label}_buy_th", 2.0), step=0.1, key=f"{label}_buy_th")
        sell_gain = st.number_input(f"{label} 매도 기준(%)", value=st.session_state.get(f"{label}_sell", 4.0), step=0.1, key=f"{label}_sell")
        cut_days = st.number_input(f"{label} 손절일", value=st.session_state.get(f"{label}_cut", 10), step=1, key=f"{label}_cut")
        st.caption("- 매수 기준: 일간 변동률이 해당 값 이하일 때 매수\n- 매도 기준: 평균단가 대비 수익률\n- 손절일: 보유일 기준 자동 매도")
    return {
        "tiers": tier_weights,
        "buy_threshold": buy_th,
        "sell_gain": sell_gain,
        "cut_days": int(cut_days)
    }

# 기본 티어 설정값(예시)
init_tiers_bottom = [10, 15, 15, 20, 20, 10, 10]
init_tiers_mid = [14.3]*7
init_tiers_top = [20, 20, 20, 15, 15, 5, 5]

mode_cols = st.columns(3)
with mode_cols[0]:
    params_bottom = mode_block("바닥", init_tiers_bottom)
with mode_cols[1]:
    params_mid = mode_block("중간", init_tiers_mid)
with mode_cols[2]:
    params_top = mode_block("천장", init_tiers_top)

st.markdown("---")
st.markdown("## 파라미터 세트 저장/불러오기")
set_save_col, set_load_col = st.columns(2)

with set_save_col:
    st.markdown("#### 저장")
    set_name = st.text_input("세트 이름", value="기본세트", key="save_set_name")
    if st.button("저장", key="save_set_btn"):
        save_params_set(set_name, {
            "바닥": params_bottom,
            "중간": params_mid,
            "천장": params_top
        })
        st.success(f"'{set_name}' 세트가 저장되었습니다.")

with set_load_col:
    st.markdown("#### 불러오기/삭제")
    set_names = get_params_set_names()
    selected_set = st.selectbox("세트 선택", set_names, key="param_set_select")
    col_load, col_del = st.columns([1,1])
    with col_load:
        if st.button("불러오기", key="load_set_btn"):
            st.session_state["load_set_name"] = selected_set
            st.session_state["load_triggered"] = True
            st.rerun()
    with col_del:
        if st.button("삭제", key="del_set_btn"):
            delete_params_set(selected_set)
            st.success(f"'{selected_set}' 세트가 삭제되었습니다.")
            st.rerun()

st.markdown("---")
st.markdown("## 추가 옵션")
o1, o2 = st.columns(2)
with o1:
    buy_on_sell_day = st.checkbox("매도날 매수 허용", value=True)
with o2:
    buy_on_cut_day = st.checkbox("손절날 매수 허용", value=False)

# -----------------------------
# 실행
# -----------------------------
st.markdown("---")
st.markdown("<div style='text-align:center;'>", unsafe_allow_html=True)
run = st.button("🚀 백테스트 실행", use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

if run:
    with st.spinner("데이터 로딩 및 백테스트 수행 중..."):
        price_df = load_prices(ticker, start, end)
        ref_df = load_prices(ref_ticker, start, end)
        if price_df.empty or ref_df.empty:
            st.error("데이터를 불러올 수 없습니다. 종목 코드/기간을 확인하세요.")
        else:
            print(price_df)
            print(ref_df)
            mode_params = {
                "바닥": params_bottom,
                "중간": params_mid,
                "천장": params_top
            }
            eq_df, trades_df, results = backtest_center_mode(
                price_df=price_df,
                ref_df=ref_df.rename(columns={"close":"close_ref"}),
                base_ts=pd.to_datetime(base_date),
                bottom_pct=bottom_pct,
                top_pct=top_pct,
                initial_cash=initial_cash,
                mode_params=mode_params,
                buy_on_sell_day=buy_on_sell_day,
                buy_on_cut_day=buy_on_cut_day
            )

   # ...existing code...

    if eq_df is None:
        st.error("교집합 날짜 구간에 데이터가 없습니다.")
    else:
        # 결과 카드 UI: 3개씩 2행으로 배치
        st.markdown("""
        <style>
        .result-card-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            grid-gap: 32px;
            max-width: 800px;
            margin: 0 auto 32px auto;
        }}
        .result-card-item {{
            background: #181A1B;
            border-radius: 12px;
            padding: 18px 0;
            color: #fff;
            min-width: 140px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .result-title {{
            font-size: 1.05em;
            color: #aaa;
            margin-bottom: 8px;
        }}
        .result-value {{
            font-size: 1.45em;
            font-weight: bold;
            color: #FF9800;
            letter-spacing: 1px;
        }}
        </style>
        <div class="result-card-grid">
            <div class="result-card-item">
                <div class="result-title">총자산</div>
                <div class="result-value">${:,.2f}</div>
            </div>
            <div class="result-card-item">
                <div class="result-title">수익률</div>
                <div class="result-value">{:.2f}%</div>
            </div>
            <div class="result-card-item">
                <div class="result-title">CAGR</div>
                <div class="result-value">{:.2f}%</div>
            </div>
            <div class="result-card-item">
                <div class="result-title">MDD</div>
                <div class="result-value">{:.2f}%</div>
            </div>
            <div class="result-card-item">
                <div class="result-title">누적실현</div>
                <div class="result-value">${:,.2f}</div>
            </div>
            <div class="result-card-item">
                <div class="result-title">승률</div>
                <div class="result-value">{:.2f}%</div>
            </div>
        </div>
        """.format(
            results['총자산'],
            results['수익률'],
            results['CAGR'],
            results['MDD'],
            results['누적실현'],
            results['승률']
        ), unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["자산곡선", "일별 수익률", "MDD"])
        with tab1:
            fig, ax = plt.subplots(figsize=(10,4))
            ax.plot(eq_df.index, eq_df["equity"], label="Equity", color="#0072B5")
            ax.set_title("Equity Curve")
            ax.grid(True, alpha=0.3)
            ax.legend()
            st.pyplot(fig)
        with tab2:
            eq_df["daily_return"] = eq_df["equity"].pct_change() * 100
            fig2, ax2 = plt.subplots(figsize=(10,4))
            ax2.plot(eq_df.index, eq_df["daily_return"], label="Daily Return", color="#FF9800")
            ax2.set_title("Daily Return (%)")
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            st.pyplot(fig2)
        with tab3:
            roll_max = eq_df["equity"].cummax()
            dd = eq_df["equity"] / roll_max - 1.0
            fig3, ax3 = plt.subplots(figsize=(10,4))
            ax3.plot(eq_df.index, dd * 100, label="Drawdown (%)", color="#E53935")
            ax3.set_title("MDD Curve")
            ax3.grid(True, alpha=0.3)
            ax3.legend()
            st.pyplot(fig3)

        st.markdown("### 거래 내역")
        if trades_df.empty:
            st.info("거래 내역이 없습니다.")
        else:
            view = trades_df.copy()
            view["date"] = view["date"].dt.strftime("%Y-%m-%d")
            st.dataframe(view, use_container_width=True)
            csv = view.to_csv(index=False).encode('utf-8')
            st.download_button("거래내역 다운로드", data=csv, file_name="trades.csv", mime="text/csv", key="download_trades")