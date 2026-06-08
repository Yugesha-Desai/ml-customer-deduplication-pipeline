from pydantic import BaseModel, EmailStr
from typing import Optional


class CustomerRecord(BaseModel):
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    zip: Optional[str] = None
    address: Optional[str] = None


class MatchRequest(BaseModel):
    record_a: CustomerRecord
    record_b: CustomerRecord


class MatchResponse(BaseModel):
    match_probability: float
    is_duplicate: bool
    canonical_id: Optional[str] = None
    threshold_used: float


class DedupeJobRequest(BaseModel):
    input_table: str
    output_table: str
    match_threshold: float = 0.85


class DedupeJobResponse(BaseModel):
    job_id: str
    status: str
    input_records: Optional[int] = None
    duplicate_pairs: Optional[int] = None
    unique_entities: Optional[int] = None
    elapsed_seconds: Optional[float] = None
