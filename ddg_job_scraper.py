import os
import pandas as pd
from datetime import datetime

# Import scraper main logic or functions from ddg_job_scraper (1).py
# (Ensure ddg_job_scraper (1).py file is renamed or imported appropriately)

DATASET_CSV = "pakistan_job_market_dataset.csv"

def merge_new_jobs(scraped_records):
    """
    Scraped job records ko existing dataset CSV me merge aur deduplicate karta hai.
    """
    if not scraped_records:
        return 0, "No new records to update."

    new_df = pd.DataFrame(scraped_records)

    if os.path.exists(DATASET_CSV):
        existing_df = pd.read_csv(DATASET_CSV)
        # Standardize column names
        existing_df.columns = [str(col).strip() for col in existing_df.columns]
        
        # Combined DataFrame
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        
        # Remove duplicates based on Job Title, Company, and City
        dedup_cols = ['Job Title', 'Company', 'City']
        valid_cols = [c for c in dedup_cols if c in combined_df.columns]
        
        if valid_cols:
            combined_df.drop_duplicates(subset=valid_cols, keep='last', inplace=True)
    else:
        combined_df = new_df

    # Save back to CSV
    combined_df.to_csv(DATASET_CSV, index=False)
    return len(combined_df), "Dataset updated successfully!"