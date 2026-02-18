from pydantic import BaseModel, Field
from typing import List, Optional

class ExtractedIDInfo(BaseModel):
    patient_name: Optional[str] = Field(None, description="Extracted patient name from identity documents")
    dob: Optional[str] = Field(None, description="Date of birth")
    id_numbers: Optional[List[str]] = Field(None, description="List of ID numbers like Aadhar, PAN, Policy No, etc.")
    policy_details: Optional[str] = Field(None, description="Extracted policy details")

class DischargeSummaryInfo(BaseModel):
    diagnosis: Optional[str] = Field(None, description="Diagnosis or reason for admission")
    admit_date: Optional[str] = Field(None, description="Date of admission")
    discharge_date: Optional[str] = Field(None, description="Date of discharge")
    physician_details: Optional[str] = Field(None, description="Details of the treating physician")

class BillItem(BaseModel):
    description: str = Field(..., description="Description of the item or service")
    cost: float = Field(..., description="Cost of the item")

class ItemizedBillInfo(BaseModel):
    items: List[BillItem] = Field(default_factory=list, description="List of items in the bill")
    total_amount: float = Field(..., description="Total amount calculated from the bill")

class AggregatedData(BaseModel):
    claim_id: str
    id_info: Optional[ExtractedIDInfo] = None
    discharge_summary: Optional[DischargeSummaryInfo] = None
    itemized_bill: Optional[ItemizedBillInfo] = None
    status: str = "processed"
    document_classes: dict[int, str] = Field(default_factory=dict, description="Mapping of page number to document type")
