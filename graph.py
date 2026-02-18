from typing import TypedDict, Annotated, List, Dict, Optional
from langgraph.graph import StateGraph, END
from agents import segregate_pdf, extract_id_info, extract_discharge_summary, extract_itemized_bill
from models import ExtractedIDInfo, DischargeSummaryInfo, ItemizedBillInfo, AggregatedData
import asyncio

class State(TypedDict):
    pdf_bytes: bytes
    page_data: Dict[int, Dict[str, str]] # Changed from page_classifications
    extracted_id_info: Optional[ExtractedIDInfo]
    extracted_discharge_summary: Optional[DischargeSummaryInfo]
    extracted_itemized_bill: Optional[ItemizedBillInfo]
    aggregated_data: Optional[AggregatedData]

async def segregator_node(state: State):
    print("Segregating PDF pages...")
    pdf_bytes = state["pdf_bytes"]
    page_data = await segregate_pdf(pdf_bytes)
    return {"page_data": page_data}

async def id_extractor_node(state: State):
    print("Extracting ID Info...")
    page_data = state["page_data"]
    
    # Collect text from relevant pages
    target_text = ""
    for page_num, data in page_data.items():
        if data["type"] == "identity_document":
            target_text += data["text"] + "\n"
    
    if not target_text.strip():
        print("No ID pages found.")
        return {"extracted_id_info": ExtractedIDInfo()}

    id_info = await extract_id_info(target_text)
    return {"extracted_id_info": id_info}

async def discharge_summary_extractor_node(state: State):
    print("Extracting Discharge Summary...")
    page_data = state["page_data"]
    
    target_text = ""
    for page_num, data in page_data.items():
        if data["type"] == "discharge_summary":
            target_text += data["text"] + "\n"
    
    if not target_text.strip():
        print("No discharge summary pages found.")
        return {"extracted_discharge_summary": DischargeSummaryInfo()}

    ds_info = await extract_discharge_summary(target_text)
    return {"extracted_discharge_summary": ds_info}

async def itemized_bill_extractor_node(state: State):
    print("Extracting Itemized Bill...")
    page_data = state["page_data"]
    
    target_text = ""
    for page_num, data in page_data.items():
        if data["type"] == "itemized_bill":
            target_text += data["text"] + "\n"
    
    if not target_text.strip():
        print("No itemized bill pages found.")
        return {"extracted_itemized_bill": ItemizedBillInfo(items=[], total_amount=0.0)}

    bill_info = await extract_itemized_bill(target_text)
    return {"extracted_itemized_bill": bill_info}

async def aggregator_node(state: State):
    print("Aggregating results...")
    extracted_id = state.get("extracted_id_info")
    extracted_ds = state.get("extracted_discharge_summary")
    extracted_bill = state.get("extracted_itemized_bill")
    
    # Reconstruct simple map for output
    doc_classes = {p: d["type"] for p, d in state["page_data"].items()}
    
    aggregated = AggregatedData(
        claim_id="generated_id_placeholder",
        id_info=extracted_id,
        discharge_summary=extracted_ds,
        itemized_bill=extracted_bill,
        document_classes=doc_classes
    )
    return {"aggregated_data": aggregated}

# Build the graph
workflow = StateGraph(State)

workflow.add_node("segregator", segregator_node)
workflow.add_node("id_extractor", id_extractor_node)
workflow.add_node("discharge_summary_extractor", discharge_summary_extractor_node)
workflow.add_node("itemized_bill_extractor", itemized_bill_extractor_node)
workflow.add_node("aggregator", aggregator_node)

# Set entry point
workflow.set_entry_point("segregator")

# Add edges - from segregator to all extractors in parallel
workflow.add_edge("segregator", "id_extractor")
workflow.add_edge("segregator", "discharge_summary_extractor")
workflow.add_edge("segregator", "itemized_bill_extractor")

# All extractors to aggregator
workflow.add_edge("id_extractor", "aggregator")
workflow.add_edge("discharge_summary_extractor", "aggregator")
workflow.add_edge("itemized_bill_extractor", "aggregator")

workflow.add_edge("aggregator", END)

app_graph = workflow.compile()
