import numpy as np
import pandas as pd
import yfinance as yf
from typing import TypedDict, Dict, Any, List
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from sklearn.covariance import LedoitWolf
from pydantic import BaseModel, Field # Added for Structured Output
import json

# --- 1. Institutional State Definition ---
class PortfolioState(TypedDict):
    allocations: Dict[str, float]
    headline: str
    shocks: Dict[str, float]
    order_1: str
    order_2: str
    order_3: str
    mc_results: Dict[str, Any]
    sectors: List[str]
    suggested_portfolio: Dict[str, Any] # Added to support rebalancer node

# --- Pydantic Schemas for JSON Enforcement ---
class AnalystSchema(BaseModel):
    order_1: str
    order_2: str
    order_3: str
    shocks: Dict[str, float]

class RebalancerSchema(BaseModel):
    rationale: str
    suggested_allocs: Dict[str, float]

# Fixed Mapping
SECTOR_MAP = {
    "Banking": "^NSEBANK",
    "IT": "^CNXIT",
    "Energy": "^CNXENERGY",
    "Pharma": "^CNXPHARMA",
    "Defense": "HAL.NS"
}

# --- 2. Robust Nodes ---

def analyst_reasoning_node(state: PortfolioState):
    """
    Uses Structured Output to guarantee parseable JSON without extra prose.
    """
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    structured_llm = llm.with_structured_output(AnalystSchema)
    
    sectors_list = list(SECTOR_MAP.keys())
    prompt = f"""
    SYSTEM: You are a Quant Strategist. Analyze the headline: "{state['headline']}"
    
    1. 1st Order: Detail the immediate sector-specific shocks (e.g., direct revenue hits).
    2. 2nd Order: Detail the knock-on macro effects like INR volatility, import costs, or inflation.
    3. 3rd Order: Detail the systemic response, specifically focusing on RBI policy shifts or FPI flow reversals.
    4. Shocks: Assign a numeric percentage shock (-5.0 to 5.0) for each of these sectors: {sectors_list}
    
    The responses for order_1, order_2, and order_3 must be comprehensive paragraphs, not field descriptions.
    """
    
    # response is now a Pydantic object, no manual json.loads needed
    response = structured_llm.invoke(prompt)
    
    return {
        "order_1": response.order_1,
        "order_2": response.order_2,
        "order_3": response.order_3,
        "shocks": response.shocks,
        "sectors": sectors_list
    }

def quant_math_node(state: PortfolioState):
    """
    Implements Ledoit-Wolf Shrinkage for Covariance estimation.
    """
    # 1. Fetch Data
    tickers = [SECTOR_MAP[s] for s in state['sectors']]
    data = yf.download(tickers, period="2y", interval="1d")['Close']
    returns_df = data.pct_change().dropna()
    
    # 2. Align Shocks with Data Columns
    ordered_shocks = []
    for col in returns_df.columns:
        sector_name = [k for k, v in SECTOR_MAP.items() if v == col][0]
        shock_val = state['shocks'].get(sector_name, 0)
        ordered_shocks.append((shock_val / 100) / 252)

    # 3. Ledoit-Wolf Shrinkage
    lw = LedoitWolf().fit(returns_df)
    shrunk_cov = lw.covariance_
    avg_daily_returns = returns_df.mean().values + np.array(ordered_shocks)
    
    # 4. Monte Carlo Simulation
    weights = np.array([state['allocations'][s] for s in state['sectors']]) / 100
    rng = np.random.default_rng(seed=42)
    iterations = 10000
    
    correlated_random_rets = rng.multivariate_normal(
        avg_daily_returns, shrunk_cov, size=iterations, method='cholesky'
    )
    
    portfolio_sims = np.dot(correlated_random_rets, weights)
    
    return {
        "mc_results": {
            "var_95": np.percentile(portfolio_sims, 5),
            "expected_return": np.mean(portfolio_sims),
            "raw_sims": portfolio_sims.tolist()
        }
    }

def rebalancer_node(state: PortfolioState):
    """
    Suggests a 'Hedged' portfolio using Structured Output to prevent JSON errors.
    """
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    structured_llm = llm.with_structured_output(RebalancerSchema)
    
    prompt = f"""
    Based on this Stress Test:
    - 1st Order Impact: {state['order_1']}
    - 95% VaR: {state['mc_results'].get('var_95', 0)*100:.2f}%
    - Current Shocks: {state['shocks']}
    
    SUGGEST a rebalanced portfolio allocation (total 100%) to mitigate these specific risks.
    """
    response = structured_llm.invoke(prompt)
    
    return {
        "suggested_portfolio": {
            "rationale": response.rationale,
            "suggested_allocs": response.suggested_allocs
        }
    }

def build_graph():
    workflow = StateGraph(PortfolioState)
    workflow.add_node("analyst", analyst_reasoning_node)
    workflow.add_node("quant", quant_math_node)
    workflow.add_node("rebalancer", rebalancer_node)
    
    workflow.set_entry_point("analyst")
    workflow.add_edge("analyst", "quant")
    workflow.add_edge("quant", "rebalancer")
    workflow.add_edge("rebalancer", END)
    return workflow.compile()