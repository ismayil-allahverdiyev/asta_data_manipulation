
import os

from pathlib import Path
import tarfile
import pandas as pd
import requests
from dotenv import load_dotenv
from dataset.sampling import identifying_dataset, sampling_dataset, inspect_archive
from filtering.wake_word import filter_metadata


load_dotenv()

def get_dataset_info(config: dict) -> dict:
    url = f"{config['common_voice']['base_url']}/datasets/{config['common_voice']['dataset_ID']}"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    return response.json()

# Run this URL to request a link to install the whole mozill common voice archive
def request_download_url(config: dict) -> dict:
    """Request an authenticated, temporary download URL."""
    api_key = os.getenv("MDC_API_KEY")

    if not api_key:
        raise RuntimeError(
            "MDC_API_KEY is not set. Configure your API key first."
        )

    url = f"{config['common_voice']['base_url']}/datasets/{config['common_voice']['dataset_ID']}/download"

    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout=30,
    )
    response.raise_for_status()

    return response.json()

# Get initial overview of its contents
def get_common_voice_archive_details(config: dict) -> None:
    inspect_archive(config["common_voice"]["archive_path"], 30)
            
# Loading a TSV metadata file directly from a Common Voice tar archive.
def load_validated_metadata(
    config: dict,
    archive_path: str | Path,
    filename: str = "validated.tsv",
) -> pd.DataFrame:
    archive_path = Path(archive_path)
    output_dir = Path(config["common_voice"]["folder_path"])

    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    with tarfile.open(archive_path, mode="r|*") as archive:
        for member in archive:
            if Path(member.name).name == filename:
                extracted_file = archive.extractfile(member)
                if extracted_file is None:
                    raise RuntimeError(f"Could not read {filename}")

                with extracted_file, output_path.open("wb") as destination:
                    while chunk := extracted_file.read(1024 * 1024):
                        destination.write(chunk)

                break
        else:
            raise FileNotFoundError(
                f"{filename} not found inside {archive_path.name}"
            )

    return pd.read_csv(output_path, sep="\t")

# Filtering metadata to seperate into easy and hard negatives
def filter_common_voice_metadata(config: dict) -> None:
    filter_metadata(
        keyword="asta",
        read_directory=config["common_voice"]["metadata_path"],
        write_directory=config["common_voice"]["custom_metadata_path"]
    )

# Splitting the filtered metadata into hard and easy negatives, and extracting the corresponding MP3 files from the Common Voice archive.
def split_mp3_files(config: dict) -> None:
    res = identifying_dataset(
        dataset=pd.read_csv(
            config["common_voice"]["custom_metadata_path"], sep="\t"
        ),
        sample_size=100000,
        random_state=42,
    )
    
    print(f"Hard negatives: {len(res['hard_negatives']):,}")
    print(f"Easy negatives: {len(res['easy_negatives']):,}")
    
    sampling_dataset(
        hard_negatives_dataset=res["hard_negatives"],
        easy_negatives_dataset=res["easy_negatives"],
        hard_negative_dir=config["common_voice"]["hard_negative_dir"],
        easy_negative_dir=config["common_voice"]["easy_negative_dir"],
        data_dir=config["common_voice"]["archive_path"],
    )


if __name__ == "__main__":
    # First we get the details of the Common Voice archive, 
    # then we load the validated metadata from the archive, 
    # filter it for the keyword "asta", and finally split the filtered metadata into hard and easy negatives, 
    # extracting the corresponding MP3 files from the Common Voice archive.
    print("Filtering metadata completed.")