"""
Input cleaning and blocking key generation for deduplication pipeline.
Prepares customer records for Splink probabilistic matching.
"""

import pandas as pd
import numpy as np
import re
import unicodedata
from typing import Optional


def normalize_name(name: Optional[str]) -> Optional[str]:
    """Lowercase, strip accents, remove punctuation."""
    if not name or pd.isna(name):
        return None
    name = str(name).lower().strip()
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    name = re.sub(r"[^a-z\s]", "", name).strip()
    return name or None


def normalize_phone(phone: Optional[str]) -> Optional[str]:
    """Extract digits only, validate US phone length."""
    if not phone or pd.isna(phone):
        return None
    digits = re.sub(r"\D", "", str(phone))
    if digits.startswith("1") and len(digits) == 11:
        digits = digits[1:]
    return digits if len(digits) == 10 else None


def normalize_email(email: Optional[str]) -> Optional[str]:
    """Lowercase and strip email addresses."""
    if not email or pd.isna(email):
        return None
    return str(email).lower().strip()


def normalize_zip(zipcode: Optional[str]) -> Optional[str]:
    """Extract 5-digit ZIP code."""
    if not zipcode or pd.isna(zipcode):
        return None
    digits = re.sub(r"\D", "", str(zipcode))
    return digits[:5] if len(digits) >= 5 else None


def generate_blocking_keys(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add blocking keys to reduce comparison space.
    Blocking strategy: same (first 3 chars of last name + zip) OR same (phone last 4 digits).
    Reduces O(n²) pairs to manageable O(n·k).
    """
    df = df.copy()

    # Blocking key 1: first 3 chars of last_name + zip5
    df["block_name_zip"] = (
        df["last_name_norm"].str[:3].fillna("XXX") + "_" +
        df["zip_norm"].fillna("00000")
    )

    # Blocking key 2: last 4 digits of phone
    df["block_phone_suffix"] = df["phone_norm"].str[-4:].fillna("0000")

    # Soundex-style: first char of first + first char of last
    df["block_initials"] = (
        df["first_name_norm"].str[0].fillna("X") +
        df["last_name_norm"].str[0].fillna("X")
    )

    return df


def prepare_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preparation pipeline: normalize all fields and generate blocking keys.

    Expected input columns: first_name, last_name, email, phone, zip, address
    """
    df = df.copy()

    # Assign unique record ID if not present
    if "record_id" not in df.columns:
        df["record_id"] = [f"REC{i:08d}" for i in range(len(df))]

    # Normalize fields
    df["first_name_norm"] = df.get("first_name", pd.Series(dtype=str)).apply(normalize_name)
    df["last_name_norm"] = df.get("last_name", pd.Series(dtype=str)).apply(normalize_name)
    df["email_norm"] = df.get("email", pd.Series(dtype=str)).apply(normalize_email)
    df["phone_norm"] = df.get("phone", pd.Series(dtype=str)).apply(normalize_phone)
    df["zip_norm"] = df.get("zip", pd.Series(dtype=str)).apply(normalize_zip)

    # Generate blocking keys
    df = generate_blocking_keys(df)

    return df


def generate_sample_customers(n: int = 100_000, dupe_rate: float = 0.08,
                               seed: int = 42) -> pd.DataFrame:
    """Generate synthetic customer records with realistic duplicates."""
    from faker import Faker
    fake = Faker()
    Faker.seed(seed)
    np.random.seed(seed)

    records = []
    for i in range(n):
        first = fake.first_name()
        last = fake.last_name()
        records.append({
            "record_id": f"REC{i:08d}",
            "first_name": first,
            "last_name": last,
            "email": fake.email(),
            "phone": fake.numerify("##########"),
            "zip": fake.zipcode(),
            "address": fake.street_address(),
            "dob": fake.date_of_birth(minimum_age=18, maximum_age=85).isoformat(),
        })

    df = pd.DataFrame(records)

    # Inject duplicates with realistic variations
    n_dupes = int(n * dupe_rate)
    source_rows = df.sample(n_dupes, random_state=seed).copy()
    source_rows["record_id"] = [f"REC{n + i:08d}" for i in range(n_dupes)]

    # Introduce noise
    for idx in source_rows.index:
        noise = np.random.choice(["typo_name", "email_variant", "phone_digit", "none"])
        if noise == "typo_name":
            name = source_rows.at[idx, "first_name"]
            if len(name) > 2:
                pos = np.random.randint(1, len(name) - 1)
                source_rows.at[idx, "first_name"] = name[:pos] + name[pos + 1:]
        elif noise == "email_variant":
            email = source_rows.at[idx, "email"]
            source_rows.at[idx, "email"] = email.replace(".", "_") if "." in email else email
        elif noise == "phone_digit":
            phone = source_rows.at[idx, "phone"]
            pos = np.random.randint(0, len(phone))
            source_rows.at[idx, "phone"] = (phone[:pos] +
                                             str(np.random.randint(0, 10)) + phone[pos + 1:])

    return pd.concat([df, source_rows], ignore_index=True)


if __name__ == "__main__":
    print("Generating sample customer data...")
    df_raw = generate_sample_customers(100_000, dupe_rate=0.08)
    df_prepped = prepare_records(df_raw)
    print(f"Prepared {len(df_prepped):,} records with blocking keys")
    print(df_prepped[["record_id", "first_name_norm", "last_name_norm",
                       "block_name_zip", "block_phone_suffix"]].head())
