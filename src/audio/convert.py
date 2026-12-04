from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3"}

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
        if input_path.suffix.lower() in AUDIO_EXTENSIONS:
            relative_path = input_path.relative_to(input_dir)
            output_path = output_dir / relative_path.with_suffix(".wav")

            print(f"Processing {input_path} -> {output_path}")
            process_pipeline_audio(str(input_path), str(output_path))
            processed_count += 1

    print(f"Finished processing {processed_count} files.")

def process_pipeline_audio(input_path: str, output_path: str):
    """
    Load audio, convert to mono and resample to 16 kHz, then save as 16-bit PCM WAV.
    """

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
    
    process_whole_folder(
        input_dir=config["librispeech"]["extracted_path"],
        output_dir=config["librispeech"]["processed_path"]
    )
    print("Audio processing for LibriSpeech completed successfully.")
    
    process_whole_folder(
        input_dir=config["musan"]["extracted_path"],
        output_dir=config["musan"]["processed_path"]
    )
    print("Audio processing for MUSAN music completed successfully.")