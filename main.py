from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from chat_service import ChatRequest, ChatResponse, ask_ollama
import uvicorn

app = FastAPI(
    title="Portfolio Chatbot (Ollama)",
    description="Financial portfolio summary and risk explanation chatbot",
    version="1.0.0"
)

@app.get("/")
def root():
    return {"message": "Portfolio Explanation API"}

@app.get("/health")
def health():
    return {"status": "ok", "service": "portfolio-chatbot"}

@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Endpoint to analyze and explain portfolio composition and risk.
    
    Expected JSON structure:
    {
        "question": "Explain the portfolio breakdown and risk profile.",
        "portfolio": [
            {
                "id": 1,
                "symbol": "AAPL",
                "assetName": "APPLE",
                "assetType": "EQUITY",
                "quantity": 100.0,
                "avgBuyPrice": 150.0,
                "currentPrice": 180.0,
                "profit": 3000.0
            }
        ]
    }
    """
    try:
        # Validate and process the request
        answer = ask_ollama(request)
        return ChatResponse(answer=answer)
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        # Log the error for debugging
        print(f"Runtime error: {re_err}")
        raise HTTPException(
            status_code=502, 
            detail=f"AI service error: {str(re_err)}"
        )
    except Exception as e:
        # Log the unexpected error
        print(f"Unexpected error: {e}")
        raise HTTPException(
            status_code=500, 
            detail="Internal server error. Please try again later."
        )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)