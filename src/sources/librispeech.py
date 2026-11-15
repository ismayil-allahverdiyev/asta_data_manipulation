from pathlib import Path
import tarfile

import pandas as pd

from dataset.sampling import identifying_dataset, inspect_archive, sampling_dataset
from filtering.wake_word import filter_metadata

DATASET_DIR = Path("C:/Users/Isi/Downloads/train-clean-360.tar.gz")
LIBRISPEECH_METADATA_PATH = Path("./data/raw/librispeech/librispeech_metadata.tsv")
LIBRISPEECH_LABELED_METADATA_PATH = Path("./data/processed/librispeech/librispeech_labeled_metadata.tsv")
EASY_NEGATIVE_DIR = Path("./data/processed/librispeech/easy_negatives")
HARD_NEGATIVE_DIR = Path("./data/processed/librispeech/hard_negatives")

def get_libri_speech_archive_details() -> None:
    inspect_archive(DATASET_DIR, 30)
    
def get_libri_speech_archive_size() -> None:
    total_folders = 0
    total_subfolders = 0
    total_files = 0
        
    with tarfile.open(DATASET_DIR, "r|gz") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith("flac"):
                total_files += 1
                    
            if member.isdir() and member.name.startswith("LibriSpeech/"):
                print(f"Folder: {member.name}")
                if member.name.count("/") == 2:
                    total_folders += 1
    
                if member.name.count("/") == 3:
                    total_subfolders += 1
    
    print(f"Total folders inside LibriSpeech: {total_folders:,}")
    print(f"Total subfolders inside LibriSpeech: {total_subfolders:,}")
    print(f"Total files inside LibriSpeech: {total_files:,}")

# Create a metadata file for the LibriSpeech dataset, then we can filter it for the keyword "asta".
def create_raw_libri_speech_metadata() -> None:
    metadata = []
    
    with tarfile.open(DATASET_DIR, "r|gz") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith("trans.txt"):
                extracted_file = archive.extractfile(member)
                if extracted_file is None:
                    raise RuntimeError(f"Could not read {member.name}")

                with extracted_file:
                    for line in extracted_file:
                        decoded_line = line.decode("utf-8").strip()
                        parts = decoded_line.split(" ", 1)
                        if len(parts) == 2:
                            file_id, transcription = parts
                            metadata.append((file_id, f"{member.name.rsplit('/', 1)[0]}/{file_id}.flac", file_id, transcription))
    
    metadata_df = pd.DataFrame(metadata, columns=["file_id", "path", "sentence_id", "sentence"])
    metadata_df.to_csv(LIBRISPEECH_METADATA_PATH, index=False, sep="\t",)

# Custom filter the LibriSpeech metadata for the keyword "asta" and create a new metadata file with only the relevant entries.
def custom_filter_libri_speech_metadata() -> None:
    filter_metadata(
        keyword="asta",
        read_directory=LIBRISPEECH_METADATA_PATH,
        write_directory=LIBRISPEECH_LABELED_METADATA_PATH
    )

def split_flac_files() -> None:
    res = identifying_dataset(
        dataset=pd.read_csv(
            LIBRISPEECH_LABELED_METADATA_PATH, sep="\t"
        ),
        sample_size=104014,
        random_state=42,
    )
    
    print(f"Hard negatives: {len(res['hard_negatives']):,}")
    print(f"Easy negatives: {len(res['easy_negatives']):,}")
    
    sampling_dataset(
        hard_negatives_dataset=res["hard_negatives"],
        easy_negatives_dataset=res["easy_negatives"],
        hard_negative_dir=HARD_NEGATIVE_DIR,
        easy_negative_dir=EASY_NEGATIVE_DIR,
        data_dir=DATASET_DIR,
        tar_mode="r:gz"
    )
    
if __name__ == "__main__":    
    # First we create_raw_libri_speech_metadata to get a metadata file for the LibriSpeech dataset, then we can filter it for the keyword "asta".
    # then we can filter it for the keyword "asta" and create a new metadata file with only the relevant entries.
    # then we can split the filtered metadata into hard and easy negatives, and extract the corresponding FLAC files from the LibriSpeech archive.
    # create_raw_libri_speech_metadata()
    # custom_filter_libri_speech_metadata()
    # split_flac_files()
    print("LibriSpeech dataset processing completed.")