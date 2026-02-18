import os
import io
import json
from typing import List, Dict, Any
from pypdf import PdfReader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from pydantic import BaseModel, Field # Direct pydantic import
from models import ExtractedIDInfo, DischargeSummaryInfo, ItemizedBillInfo, AggregatedData
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("WARNING: GOOGLE_API_KEY not found in environment variables.")

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0, google_api_key=api_key)
print("\n**************************************************")
print("AGENTS.PY LOADED: gemini-2.0-flash-lite configured")
print("**************************************************\n")

document_types = [
    "claim_forms",
    "cheque_or_bank_details",
    "identity_document",
    "itemized_bill",
    "discharge_summary",
    "prescription",
    "investigation_report",
    "cash_receipt",
    "other"
]

import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# ... (imports remain)

# Helper for retries
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global semaphore to limit concurrent API calls
api_semaphore = asyncio.Semaphore(1)

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=retry_if_exception_type(Exception),
    before_sleep=lambda retry_state: logger.warning(f"Retrying API call... Attempt #{retry_state.attempt_number}. Exception: {retry_state.outcome.exception()}")
)
async def invoke_with_retry(prompt_formatted):
    async with api_semaphore:
        # Rate limit safety: ensure we don't hit the API too fast even with sequential calls
        await asyncio.sleep(5) 
        return await llm.ainvoke(prompt_formatted)

async def segregate_pdf(pdf_bytes: bytes) -> Dict[int, Dict[str, str]]:
    """
    Classifies each page of the PDF into one of the document types.
    Returns a dictionary mapping page number to a dict containing 'type' and 'text'.
    """
    reader = PdfReader(io.BytesIO(pdf_bytes))
    page_data = {}
    
    classification_prompt = PromptTemplate.from_template(

        """
        You are an expert document classifier for medical insurance claims.
        Analyze the following text extracted from a document page and classify it into EXACTLY ONE of the following categories:
        {document_types}
        
        Text from page:
        {page_text}
        
        Return ONLY the category name. Do not add any explanation.
        """
    )

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        # Truncate text if too long to fit in context window, though gemini handles large context well.
        text_snippet = text[:5000] 
        
        try:
            if i > 0:
                # Rate limit safety: 5s delay
                await asyncio.sleep(5) 
                
            formatted_prompt = classification_prompt.format(
                document_types=", ".join(document_types),
                page_text=text_snippet
            )
            response = await invoke_with_retry(formatted_prompt)
            category = response.content.strip().replace("'", "").replace('"', "")
            
            if category not in document_types:
                category = "other"
        except Exception as e:
            print(f"Error extracting/classifying page {i}: {e}")
            category = "other"
            
        page_data[i] = {"type": category, "text": text}
        print(f"Page {i} classified as: {category}")

    return page_data

async def extract_id_info(text: str) -> ExtractedIDInfo:
    if not text:
        return ExtractedIDInfo()
    
    prompt = PromptTemplate.from_template(
        """
        Extract the following information from the provided identity document text:
        - Patient Name
        - Date of Birth
        - ID Numbers (e.g., Aadhar, PAN, Policy No)
        - Policy Details
        
        Text:
        {text}
        
        Format the output as a JSON object with keys: patient_name, dob, id_numbers (list), policy_details.
        """
    )
    try:
        formatted_prompt = prompt.format(text=text)
        response = await invoke_with_retry(formatted_prompt)
        result = response.content.strip()
        # Cleanup JSON markdown if present
        if result.startswith("```json"):
            result = result[7:-3]
        elif result.startswith("```"):
            result = result[3:-3]
            
        data = json.loads(result)
        return ExtractedIDInfo(**data)
    except Exception as e:
        print(f"Error extracting ID info: {e}")
        return ExtractedIDInfo()

async def extract_discharge_summary(text: str) -> DischargeSummaryInfo:
    if not text:
       return DischargeSummaryInfo()

    prompt = PromptTemplate.from_template(
        """
        Extract the following information from the discharge summary text:
        - Diagnosis
        - Admission Date
        - Discharge Date
        - Physician Details
        
        Text:
        {text}
        
        Format the output as a JSON object with keys: diagnosis, admit_date, discharge_date, physician_details.
        """
    )
    
    try:
        formatted_prompt = prompt.format(text=text)
        response = await invoke_with_retry(formatted_prompt)
        result = response.content.strip()
        if result.startswith("```json"):
            result = result[7:-3]
        elif result.startswith("```"):
            result = result[3:-3]
        data = json.loads(result)
        return DischargeSummaryInfo(**data)
    except Exception as e:
        print(f"Error extracting discharge summary: {e}")
        return DischargeSummaryInfo()

async def extract_itemized_bill(text: str) -> ItemizedBillInfo:
    if not text:
        return ItemizedBillInfo(items=[], total_amount=0.0)

    prompt = PromptTemplate.from_template(
        """
        Extract the itemized bill details from the text. 
        List each item with its description and cost.
        Calculate the total amount.
        
        Text:
        {text}
        
        Format the output as a JSON object with keys: 
        items: list of objects with 'description' and 'cost'
        total_amount: float
        """
    )
    
    try:
        formatted_prompt = prompt.format(text=text)
        response = await invoke_with_retry(formatted_prompt)
        result = response.content.strip()
        if result.startswith("```json"):
            result = result[7:-3]
        elif result.startswith("```"):
            result = result[3:-3]
        data = json.loads(result)
        return ItemizedBillInfo(**data)
    except Exception as e:
        print(f"Error extracting itemized bill: {e}")
        return ItemizedBillInfo(items=[], total_amount=0.0)
