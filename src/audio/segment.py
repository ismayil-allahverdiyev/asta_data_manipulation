import subprocess
from pathlib import Path

TARGET_SR = 16000

def wav_split_pipeline_audio(input_path: str, output_path: str, chunk_duration: float):
    """
    Split a WAV file into chunks of a given duration (seconds).

    Args:
        input_path: Path to the input WAV file.
        output_path: Path where chunks will be saved.
        chunk_duration: Duration of each chunk in seconds.
    """

    input_path = Path(input_path)
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = output_dir / f"{input_path.stem}_%04d.wav"

    command = [
        "ffmpeg",
        "-i", str(input_path),
        "-f", "segment",
        "-segment_time", str(chunk_duration),
        "-reset_timestamps", "1",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_pattern)
    ]

    subprocess.run(command, check=True)

    print(f"Audio split successfully: {output_dir}")
    
def split_whole_folder(input_dir: str, output_dir: str, chunk_duration: float):
    """
    Split all WAV audio files in a folder into chunks of a given duration (seconds).
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    processed_count = 0
    print(f"Starting to split audio files in {input_dir} into chunks of {chunk_duration} seconds.")
    for input_path in input_dir.rglob("*.wav"):  
        relative_path = input_path.relative_to(input_dir)
        output_subdir = output_dir / relative_path.parent

        print(f"Splitting {input_path} into chunks of {chunk_duration} seconds.")
        wav_split_pipeline_audio(str(input_path), str(output_subdir), chunk_duration)
        processed_count += 1

    print(f"Finished splitting {processed_count} files.")
    
def callback_function_split(config: dict):
    """
    Callback function to split audio files based on the provided configuration.
    """

    # split_whole_folder(
    #     input_dir=config["common_voice"]["processed_hard_negatives_path"],
    #     output_dir=config["common_voice"]["hard_negative_split_dir"],
    #     chunk_duration=2
    # )
    # print("Audio splitting for Common Voice completed successfully.")
    
    # split_whole_folder(
    #     input_dir=config["common_voice"]["processed_easy_negatives_path"],
    #     output_dir=config["common_voice"]["easy_negative_split_dir"],
    #     chunk_duration=2
    # )
    
    # split_whole_folder(
    #     input_dir=config["librispeech"]["processed_hard_negatives_path"],
    #     output_dir=config["librispeech"]["hard_negative_split_dir"],
    #     chunk_duration=3
    # )
    # print("Audio splitting for LibriSpeech completed successfully.")
    
    # split_whole_folder(
    #     input_dir=config["librispeech"]["processed_easy_negatives_path"],
    #     output_dir=config["librispeech"]["easy_negative_split_dir"],
    #     chunk_duration=3
    # )
    
    # split_whole_folder(
    #     input_dir=config["musan"]["processed_easy_negatives_path"],
    #     output_dir=config["musan"]["easy_negative_split_dir"],
    #     chunk_duration=4
    # )
    # print("Audio splitting for MUSAN completed successfully.")
    
    # # Dataset statistics after audio segmentation:
    # # Common Voice:
    # #   Easy negatives: 98,347 original -> 297,816 segments
    # #   Hard negatives: 1,653 original -> 5,899 segments
    # #
    # # LibriSpeech:
    # #   Easy negatives: 103,938 original -> 488,292 segments
    # #   Hard negatives: 76 original -> 384 segments
    # #
    # # MUSAN:
    # #   Easy negatives: 1,590 original -> 44,794 segments
    # #
    # # Total:
    # #   Original audio files: 205,604
    # #   Segmented audio files: 837,185
    # #
    # # Segmentation significantly increased the dataset size,
    # # providing more short audio samples for wake-word detector training.