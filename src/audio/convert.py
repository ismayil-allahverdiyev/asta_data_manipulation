from pathlib import Path
import subprocess

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a"}

def load_audio(path: str):
    """
    Load audio, convert to mono and resample to 16 kHz.
    Returns a float32 NumPy array.
    """

    audio, sr = librosa.load(
        Path(path),
        sr=TARGET_SR,
        mono=True
    )
    
    print(f"Loaded audio from {path} with shape: {audio.shape}, dtype: {audio.dtype}, sample rate: {sr}")

    if len(audio) == 0:
        raise ValueError("Empty audio file")

    return audio.astype(np.float32)

def save_audio(audio, output_path: Path):
    """
    Save as mono, 16-bit PCM WAV.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Clip to valid normalized audio range
    audio = np.clip(audio, -1.0, 1.0)

    sf.write(
        output_path,
        audio,
        TARGET_SR,
        subtype="PCM_16"
    )
    
def process_whole_folder(input_dir: str, output_dir: str):
    """
    Process all audio files in a folder and save them to the output folder.
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    processed_count = 0
    
    for input_path in input_dir.rglob("*"):  
        suffix = input_path.suffix.lower()
        if suffix in AUDIO_EXTENSIONS:
            relative_path = input_path.relative_to(input_dir)
            output_path = output_dir / relative_path.with_suffix(".wav")

            print(f"Processing {input_path} -> {output_path}")
            process_pipeline_audio(str(input_path), str(output_path), type=suffix)
            processed_count += 1

    print(f"Finished processing {processed_count} files.")

def m4a_process_pipeline_audio(input_path: str, output_path: str):
    """
    Load M4A audio, convert to mono and resample to 16 kHz, then save as 16-bit PCM WAV.
    """
    """
    Process M4A audio using FFmpeg:
        - Decode input audio
        - Convert to mono
        - Resample to TARGET_SR (16 kHz)
        - Encode as AAC-LC M4A
        - Bitrate: 64 kbps
    """

    input_path = Path(input_path)
    output_path = Path(output_path).with_suffix(".m4a")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", str(TARGET_SR),
        "-c:a", "aac",
        "-profile:a", "aac_low",
        "-b:a", "64k",
        "-movflags", "+faststart",
        str(output_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed processing {input_path}:\n"
            f"{result.stderr}"
        )

    print(f"Processed {input_path} -> {output_path}")

def process_pipeline_audio(input_path: str, output_path: str, type: str):
    """
    Load audio, convert to mono and resample to 16 kHz, then save as 16-bit PCM WAV.
    """
    if type == ".m4a":
        m4a_process_pipeline_audio(input_path, output_path)
    else:
        audio = load_audio(Path(input_path))
        save_audio(audio, Path(output_path))

def callback_function_convert(config: dict):
    """
    Callback function to process audio files based on the provided configuration.
    This function processes audio files from the Common Voice dataset, the LibriSpeech dataset, and the MUSAN dataset.
    """
    
    # process_whole_folder(
    #     input_dir=config["common_voice"]["extracted_path"],
    #     output_dir=config["common_voice"]["processed_path"]
    # )
    
    # print("Audio processing for Common Voice completed successfully.")
    
    # process_whole_folder(
    #     input_dir=config["librispeech"]["extracted_path"],
    #     output_dir=config["librispeech"]["processed_path"]
    # )
    # print("Audio processing for LibriSpeech completed successfully.")
    
    # process_whole_folder(
    #     input_dir=config["musan"]["extracted_path"],
    #     output_dir=config["musan"]["processed_path"]
    # )
    # print("Audio processing for MUSAN music completed successfully.")
    
    # For User generated audios, We have to use ffmpeg to convert m4a files to m4a files 
    # since librosa does not support m4a files. We will use ffmpeg to convert m4a files 
    # to m4a files and then process them.
    
    # process_whole_folder(
    #     input_dir=config["positives"]["positives_dir"],
    #     output_dir=config["positives"]["processed_path"]
    # )
    # print("Audio processing for positives completed successfully.")
    
    # process_whole_folder(
    #     input_dir=config["negatives"]["negatives_dir"],
    #     output_dir=config["negatives"]["processed_path"]
    # )
    # print("Audio processing for negatives completed successfully.")