from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import os
import shutil
import asyncio
from typing import Dict, Any

from graph import app_graph, State
from models import AggregatedData
print("\n**************************************************")
print("MAIN.PY LOADED: SERVER RESTART DETECTED")
print("**************************************************\n")

app = FastAPI(title="Claim Processing Pipeline")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ProcessResponse(BaseModel):
    status: str
    data: AggregatedData


from agents import llm

@app.get("/")
def read_root():
    return {"status": "Service is running", "model": getattr(llm, "model", "unknown")}

@app.get("/debug")
def debug_info():
    return {
        "model": getattr(llm, "model", "unknown"),
        "model_name_attr": getattr(llm, "model_name", "unknown")
    }

@app.post("/api/process", response_model=ProcessResponse)
async def process_claim(
    claim_id: str,
    file: UploadFile = File(...)
):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    try:
        # Read file content
        content = await file.read()
        
        # Initialize state
        initial_state = {
            "pdf_bytes": content,
            "page_data": {},
            "extracted_id_info": None,
            "extracted_discharge_summary": None,
            "extracted_itemized_bill": None,
            "aggregated_data": None
        }
        
        # Run graph
        # We need to invoke the graph.
        # LangGraph invoke returns the final state.
        final_state = await app_graph.ainvoke(initial_state)
        
        aggregated_data = final_state.get("aggregated_data")
        
        if not aggregated_data:
             raise HTTPException(status_code=500, detail="Failed to aggregate data.")
             
        # Manually set claim_id since simpler state handling in nodes might skip it
        aggregated_data.claim_id = claim_id 
        
        return ProcessResponse(
            status="success",
            data=aggregated_data
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
