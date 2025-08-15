import os
import pandas as pd
import gdown # type: ignore

def download_file_from_drive(drive_url, output_path):
    """Download a file from Google Drive."""
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(output_path):
        print(f"Downloading file from {drive_url}...")
        gdown.download(drive_url, output_path, quiet=False)
    else:
        print(f"File already exists at {output_path}")

def load_data(file_path, drive_url=None):
    """Load the dataset from the specified CSV file."""
    if drive_url and not os.path.exists(file_path):
        download_file_from_drive(drive_url, file_path)
    
    print(f"Loading data from {file_path}...")
    data = pd.read_csv(file_path)
    return data

def preprocess_raw_data(drive_url, processed_file_path):
    """Download raw data from Google Drive, preprocess it, and save it."""
    raw_file_path = "data/raw/medical_qa.csv"
    
    # Create directories
    os.makedirs(os.path.dirname(raw_file_path), exist_ok=True)
    os.makedirs(os.path.dirname(processed_file_path), exist_ok=True)
    
    # Download the raw data
    download_file_from_drive(drive_url, raw_file_path)
    
    # Load and process data
    print(f"Loading raw data from {raw_file_path}...")
    raw_data = pd.read_csv(raw_file_path)
    
    print("Preprocessing data...")
    # Clean the data
    processed_data = raw_data.copy()
    processed_data['question'] = processed_data['question'].astype(str).str.strip()
    processed_data['answer'] = processed_data['answer'].astype(str).str.strip()
    
    # Remove duplicates and empty entries
    processed_data = processed_data.drop_duplicates()
    processed_data = processed_data[(processed_data['question'] != '') & (processed_data['answer'] != '')]
    
    print(f"Saving processed data to {processed_file_path}...")
    processed_data.to_csv(processed_file_path, index=False)
    
    return processed_data

def get_training_data(processed_file_path, drive_url):
    """Load or create processed training data."""
    if not os.path.exists(processed_file_path):
        return preprocess_raw_data(drive_url, processed_file_path)
    else:
        return load_data(processed_file_path)