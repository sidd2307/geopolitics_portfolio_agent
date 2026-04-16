import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from engine import build_graph
from sentinel import fetch_comprehensive_news
import os

# --- 1. Institutional Config & Global Styling ---
st.set_page_config(page_title="MacroShield IB", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    /* Compact Header Styling */
    .main-header { font-size: 24px; font-weight: 700; color: #ffffff; margin-bottom: 5px; }
    .sub-header { font-size: 14px; color: #808a93; margin-bottom: 20px; }
    
    /* Institutional Containers */
    .stMetric { background-color: #161b22; border: 1px solid #21262d; border-radius: 8px; padding: 10px; }
    div[data-testid="stExpander"] { border: 1px solid #21262d; border-radius: 8px; background-color: #0d1117; }
    
    /* Card Styling */
    .ib-card { 
        background-color: #161b22; 
        padding: 15px; 
        border-radius: 8px; 
        border: 1px solid #30363d;
        height: 100%;
    }
    .waterfall-header { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px; }
    .news-scroll {
        overflow-y: auto;
        padding-right: 10px;
    }
    .news-item { 
        font-size: 12px; 
        line-height: 1.4; 
        margin-bottom: 8px; 
        border-bottom: 1px solid #21262d; 
        padding-bottom: 4px;
        color: #c9d1d9;
    }
    
    /* Plotly Background Adjustment */
    .js-plotly-plot { border: 1px solid #21262d; border-radius: 8px; }
    </style>
""", unsafe_allow_html=True)

# --- 2. Sidebar: Strategy & Inputs (Compact) ---
with st.sidebar:
    st.markdown("<div class='main-header'>STRATEGY</div>", unsafe_allow_html=True)
    with st.expander("Portfolio Allocations", expanded=True):
        sectors = ["Banking", "IT", "Energy", "Pharma", "Defense"]
        allocs = {s: st.slider(s, 0, 100, 20) for s in sectors}
    
    total_alloc = sum(allocs.values())
    if total_alloc != 100:
        st.error(f"Allocation Error: {total_alloc}% / 100%")
    
    st.divider()
    groq_key = st.text_input("Groq API Key", type="password")
    if groq_key: os.environ["GROQ_API_KEY"] = groq_key
    
    st.markdown("---")
    st.caption("Engine: Ledoit-Wolf & Llama-3.3-70b")

# --- 3. Top Row: Intelligence Feed (Compact Grid) ---
st.markdown("<div class='main-header'>🛡️ MacroShield IB Sentinel</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Global Multi-Asset Stress Testing & Intelligence Node</div>", unsafe_allow_html=True)

news_data = fetch_comprehensive_news()
news_col1, news_col2 = st.columns(2)

with news_col1:
    with st.container(border=True):
        st.markdown("<div class='waterfall-header' style='color:#00d4ff;'>🇮🇳 Domestic Intelligence (Top 5)</div>", unsafe_allow_html=True)
        st.markdown("<div class='news-scroll'>", unsafe_allow_html=True)
        for h in news_data['india']:
            st.markdown(f"<div class='news-item'>{h}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

with news_col2:
    with st.container(border=True):
        st.markdown("<div class='waterfall-header' style='color:#ffcc00;'>🌎 Global Geopolitics (Top 5)</div>", unsafe_allow_html=True)
        st.markdown("<div class='news-scroll'>", unsafe_allow_html=True)
        for h in news_data['global']:
            st.markdown(f"<div class='news-item'>{h}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# --- 4. Main Execution Interface ---
col_head, col_btn = st.columns([4, 1])
with col_head:
    manual = st.toggle("Override with Custom Event", value=False)
    if manual:
        target_headline = st.text_input("Event Description", placeholder="e.g., Escalation in Middle-East leads to Crude spike...")
    else:
        target_headline = "DOMESTIC: " + " | ".join(news_data['india']) + " GLOBAL: " + " | ".join(news_data['global'])

with col_btn:
    st.write("") # Spacer
    run_btn = st.button("EXECUTE ANALYSIS", use_container_width=True, type="primary")

# --- 5. Output Tabs (The Redesign for Zero Scrolling) ---
if run_btn and groq_key and total_alloc == 100:
    graph = build_graph()
    with st.spinner("Processing Waterfall & Monte Carlo..."):
        initial_state = {
            "allocations": allocs, "headline": target_headline,
            "shocks": {}, "order_1": "", "order_2": "", "order_3": "",
            "mc_results": {}, "sectors": sectors, "suggested_portfolio": {}
        }
        state = graph.invoke(initial_state)

    # Institutional Tab Layout
    tab_summary, tab_waterfall, tab_rebalance = st.tabs(["📊 RISK SUMMARY", "🌊 WATERFALL ANALYSIS", "⚖️ OPTIMIZATION"])

    # --- TAB 1: SUMMARY (The 'CEO' View) ---
    with tab_summary:
        m1, m2, m3, m4 = st.columns(4)
        var_val = state['mc_results']['var_95'] * 100
        m1.metric("95% VaR", f"{var_val:.2f}%", delta_color="inverse")
        m2.metric("Expected Return", f"{state['mc_results']['expected_return']*100:.2f}%")
        m3.metric("Iterations", "10,000")
        m4.metric("Risk Status", "CRITICAL" if abs(var_val) > 3.0 else "STABLE")

        plot_col, desc_col = st.columns([2, 1])
        with plot_col:
            sims = np.array(state['mc_results']['raw_sims']) * 100
            fig = px.histogram(sims, nbins=80, title=None, color_discrete_sequence=['#00d4ff'])
            fig.update_layout(height=350, template="plotly_dark", margin=dict(l=0, r=0, t=20, b=0), bargap=0.05)
            st.plotly_chart(fig, use_container_width=True)
        
        with desc_col:
            st.markdown("<div class='waterfall-header'>Impact Interpretation</div>", unsafe_allow_html=True)
            st.write(f"This simulation maps the probability of outcomes. Your VaR indicates that in 500 out of 10,000 cases, the daily loss exceeds **{abs(var_val):.2f}%**.")
            st.info("The distribution uses Ledoit-Wolf Shrinkage to account for historical sector correlations during stress.")

    # --- TAB 2: WATERFALL (The 'Analyst' View) ---
    with tab_waterfall:
        w1, w2, w3 = st.columns(3)
        with w1:
            st.markdown("<div class='ib-card'><div class='waterfall-header'>1st Order: Direct</div>"+state['order_1']+"</div>", unsafe_allow_html=True)
        with w2:
            st.markdown("<div class='ib-card'><div class='waterfall-header'>2nd Order: Macro</div>"+state['order_2']+"</div>", unsafe_allow_html=True)
        with w3:
            st.markdown("<div class='ib-card'><div class='waterfall-header'>3rd Order: Systemic</div>"+state['order_3']+"</div>", unsafe_allow_html=True)
        
        st.write("") # Spacer
        st.markdown("<div class='waterfall-header'>Predicted Sector Shocks (%)</div>", unsafe_allow_html=True)
        shock_cols = st.columns(len(sectors))
        for idx, sec in enumerate(sectors):
            shock_cols[idx].metric(sec, f"{state['shocks'].get(sec, 0)}%")

    # --- TAB 3: OPTIMIZATION (The 'Trader' View) ---
    with tab_rebalance:
        reb_col1, reb_col2 = st.columns([1, 1.5])
        with reb_col1:
            st.markdown("<div class='waterfall-header'>Hedged Strategy</div>", unsafe_allow_html=True)
            st.caption(state['suggested_portfolio'].get('rationale', 'N/A'))
            s_data = state['suggested_portfolio'].get('suggested_allocs', {})
            st.dataframe(pd.DataFrame(list(s_data.items()), columns=["Sector", "Suggested %"]), use_container_width=True, hide_index=True)
        
        with reb_col2:
            comp_df = pd.DataFrame({
                "Sector": sectors,
                "Current": [allocs[s] for s in sectors],
                "Suggested": [s_data.get(s, 0) for s in sectors]
            }).melt(id_vars="Sector", var_name="Portfolio", value_name="Weight")
            
            fig_comp = px.bar(comp_df, x="Sector", y="Weight", color="Portfolio", barmode="group", color_discrete_map={"Current": "#444", "Suggested": "#00d4ff"})
            fig_comp.update_layout(height=300, template="plotly_dark", margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_comp, use_container_width=True)

elif not groq_key:
    st.info("💡 Enter your Groq API Key in the sidebar to begin analysis.")