from pathlib import Path
import tarfile

import pandas as pd
from dataset.sampling import inspect_archive


# Get initial overview of its contents
def get_musan_dataset_archive_details(config: dict) -> None:
    inspect_archive(config["musan"]["archive_path"], 30)
    
def get_musan_dataset_archive_size(config: dict) -> None:
    total_files = 0
        
    with tarfile.open(config["musan"]["archive_path"], "r|gz") as archive:
        for member in archive:
            if "speech" not in member.path:
                if member.isfile() and member.name.endswith(".wav"):
                    total_files += 1
    
    print(f"Total files inside musan: {total_files:,}")
    
def create_musan_metadata(config: dict) -> None:
    metadata = []
    
    with tarfile.open(config["musan"]["archive_path"], "r|gz") as archive:
        for member in archive:
            if "speech" not in member.path and member.isfile() and member.name.endswith(".wav"):
                extracted_file = archive.extractfile(member)
                if extracted_file is None:
                    raise RuntimeError(f"Could not read {member.name}")

                with extracted_file:
                    metadata.append((member.name, 0))
    
    metadata_df = pd.DataFrame(metadata, columns=["path", "type"])
    metadata_df.to_csv(config["musan"]["metadata_path"], index=False, sep="\t",)
    
def extract_musan_audio_files(config: dict) -> None:
    metadata_df = pd.read_csv(config["musan"]["metadata_path"], sep="\t")

    with tarfile.open(config["musan"]["archive_path"], "r:gz") as archive:
        for _, row in metadata_df.iterrows():
            member = archive.getmember(row["path"])
            extracted_file = archive.extractfile(member)

            if extracted_file is None:
                raise RuntimeError(f"Could not read {member.name}")

            with extracted_file:
                output_path = Path(config["musan"]["easy_negative_dir"]) / Path(row["path"]).name
                output_path.parent.mkdir(parents=True, exist_ok=True)

                with output_path.open("wb") as output_file:
                    output_file.write(extracted_file.read())
    
if __name__ == "__main__":
    # Musan dataset is a collection of music, and noise recordings. 
    # It is often used for training and evaluating speech enhancement and separation algorithms.
    # The following functions provide an overview of the dataset, create metadata, and extract audio files.
    # We start by inspecting the archive to get an overview of its contents, 
    # then we can check the size of the dataset, create metadata for the audio files, 
    # and finally extract the audio files for further processing.
    
    # get_musan_dataset_archive_details()
    # get_musan_dataset_archive_size()
    # create_musan_metadata()
    extract_musan_audio_files()