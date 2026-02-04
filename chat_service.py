from typing import List, Optional
from pydantic import BaseModel, Field, validator
import requests
import json
import time

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.1:8b"  # Updated to match your available model
FORBIDDEN_PHRASES = [
    "you should", "i recommend", "you may consider",
    "i suggest", "it would be best", "where do i put",
    "what should i do"
]
MAX_PORTFOLIO_ITEMS = 200


class Holding(BaseModel):
    id: int
    symbol: str
    assetName: str
    assetType: str
    quantity: float
    avgBuyPrice: float
    currentPrice: float
    profit: float


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    portfolio: Optional[List[Holding]] = []

    @validator("portfolio", pre=True, always=True)
    def limit_portfolio_size(cls, v):
        if v is None:
            return []
        if len(v) > MAX_PORTFOLIO_ITEMS:
            raise ValueError(f"Portfolio cannot exceed {MAX_PORTFOLIO_ITEMS} items")
        return v

    @validator("question")
    def block_advice_requests(cls, v: str):
        low = v.lower()
        for phrase in FORBIDDEN_PHRASES:
            if phrase in low:
                raise ValueError(
                    "This endpoint provides portfolio explanation only. Personal investment advice requests are not allowed."
                )
        return v


class ChatResponse(BaseModel):
    answer: str


def sanitize_language(text: str) -> str:
    low = text.lower()
    for phrase in FORBIDDEN_PHRASES:
        if phrase in low:
            return (
                text
                + "\n\n---\n"
                "Note: I can explain the portfolio and risks, but I cannot provide personal investment advice."
            )
    return text


def portfolio_to_text(portfolio: List[Holding]) -> str:
    if not portfolio:
        return "No portfolio holdings provided."
    
    # Calculate totals
    total_value = 0
    total_cost = 0
    
    lines = ["PORTFOLIO HOLDINGS:", "=" * 60]
    lines.append("Symbol | Type | Quantity | Avg Price | Current Price | Value | Profit")
    lines.append("-" * 80)
    
    for h in portfolio:
        value = h.quantity * h.currentPrice
        cost = h.quantity * h.avgBuyPrice
        total_value += value
        total_cost += cost
        lines.append(
            f"{h.symbol:6} | {h.assetType:6} | {h.quantity:8.2f} | "
            f"${h.avgBuyPrice:9.2f} | ${h.currentPrice:13.2f} | "
            f"${value:9.2f} | ${h.profit:7.2f}"
        )
    
    # Add summary
    lines.append("=" * 80)
    lines.append(f"TOTAL PORTFOLIO VALUE: ${total_value:,.2f}")
    lines.append(f"TOTAL COST BASIS: ${total_cost:,.2f}")
    lines.append(f"TOTAL UNREALIZED PROFIT: ${total_value - total_cost:,.2f}")
    
    # Calculate allocations
    equity_value = sum(h.quantity * h.currentPrice for h in portfolio if h.assetType == "EQUITY")
    cash_value = sum(h.quantity for h in portfolio if h.symbol == "CASH")
    
    if total_value > 0:
        equity_pct = (equity_value / total_value) * 100
        cash_pct = (cash_value / total_value) * 100
        lines.append(f"EQUITY ALLOCATION: {equity_pct:.1f}% (${equity_value:,.2f})")
        lines.append(f"CASH ALLOCATION: {cash_pct:.1f}% (${cash_value:,.2f})")
    
    text = "\n".join(lines)
    if len(text) > 4000:  # Reduced from 10,000 to avoid timeouts
        text = text[:4000] + "\n...truncated..."
    return text


def ask_ollama(chat_request: ChatRequest) -> str:
    """Get portfolio analysis from Ollama using llama3.1:8b model"""
    
    portfolio_text = portfolio_to_text(chat_request.portfolio)
    
    # Simplified prompt to avoid timeouts
    system_prompt = """You are a financial portfolio analyst. 
Your task is to analyze portfolio data and provide factual explanations about:
1. Portfolio composition (what assets are held, their weights)
2. Performance metrics (profits, returns)
3. Risk factors (concentration, diversification, volatility)

Rules:
- ONLY analyze the provided data
- NO investment recommendations
- NO personal advice
- Keep response concise (under 300 words)
- Focus on facts, not opinions"""

    user_prompt = f"""Question: {chat_request.question}

Here is the portfolio data to analyze:

{portfolio_text}

Please provide a factual analysis of the portfolio composition and risk profile."""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,  # Low temperature for factual responses
            "num_predict": 400,  # Limit response length
            "num_ctx": 2048,     # Context window
            "top_k": 40,
            "top_p": 0.9,
            "repeat_penalty": 1.1
        }
    }

    try:
        print(f"[Ollama] Sending request with model: {MODEL_NAME}")
        print(f"[Ollama] Prompt length: {len(user_prompt)} characters")
        
        start_time = time.time()
        
        # Increased timeout for 8B model
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)  # 5 minutes
        
        elapsed = time.time() - start_time
        print(f"[Ollama] Response received in {elapsed:.2f} seconds")
        print(f"[Ollama] Status code: {response.status_code}")
        
        if response.status_code != 200:
            error_msg = f"Ollama API error {response.status_code}"
            print(f"[Ollama] Error: {response.text[:200]}")
            raise RuntimeError(error_msg)
        
        result = response.json()
        
        # Extract content from response
        if "message" in result and "content" in result["message"]:
            content = result["message"]["content"]
        elif "response" in result:
            content = result["response"]
        else:
            content = str(result)
        
        print(f"[Ollama] Response length: {len(content)} characters")
        
        return sanitize_language(content.strip())
        
    except requests.exceptions.Timeout:
        error_msg = "Ollama request timed out after 5 minutes"
        print(f"[Ollama] {error_msg}")
        raise RuntimeError(error_msg)
    except requests.exceptions.ConnectionError:
        error_msg = f"Cannot connect to Ollama at {OLLAMA_URL}"
        print(f"[Ollama] {error_msg}")
        raise RuntimeError("Ollama service is not running. Please start it with 'ollama serve'")
    except json.JSONDecodeError as e:
        error_msg = f"Invalid JSON response from Ollama: {e}"
        print(f"[Ollama] {error_msg}")
        raise RuntimeError("Invalid response from AI service")
    except Exception as e:
        error_msg = f"Unexpected error: {type(e).__name__}: {str(e)}"
        print(f"[Ollama] {error_msg}")
        raise RuntimeError(f"AI service error: {str(e)}")