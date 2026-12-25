
from pathlib import Path


AUDIO_EXTENSIONS = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".aac"}


def count_audio_files(directory: str) -> int:
    """Count audio files directly inside a directory."""
    path = Path(directory)

    if not path.exists():
        return 0

    return sum(
        1 for file in path.iterdir()
        if file.is_file() and file.suffix.lower() in AUDIO_EXTENSIONS
    )


def callback_function_inspect(config: dict) -> dict:
    """
    Inspect original and segmented audio datasets.

    Returns statistics for each dataset and category.
    """

    datasets = {
        "Common Voice": {
            "easy": (
                config["common_voice"]["processed_easy_negatives_path"],
                config["common_voice"]["easy_negative_split_dir"],
            ),
            "hard": (
                config["common_voice"]["processed_hard_negatives_path"],
                config["common_voice"]["hard_negative_split_dir"],
            ),
        },
        "LibriSpeech": {
            "easy": (
                config["librispeech"]["processed_easy_negatives_path"],
                config["librispeech"]["easy_negative_split_dir"],
            ),
            "hard": (
                config["librispeech"]["processed_hard_negatives_path"],
                config["librispeech"]["hard_negative_split_dir"],
            ),
        },
        "MUSAN": {
            "easy": (
                config["musan"]["processed_easy_negatives_path"],
                config["musan"]["easy_negative_split_dir"],
            ),
        },
    }

    results = {}
    total_original = 0
    total_segments = 0

    print("\n" + "=" * 85)
    print("                    AUDIO DATASET INSPECTION")
    print("=" * 85)

    header = (
        f"{'Dataset':<16}"
        f"{'Category':<12}"
        f"{'Original':>12}"
        f"{'Segments':>12}"
        f"{'Added':>12}"
        f"{'Expansion':>14}"
    )

    print(header)
    print("-" * 85)

    for dataset_name, categories in datasets.items():

        results[dataset_name] = {}

        for category, (original_dir, split_dir) in categories.items():

            original_count = count_audio_files(original_dir)
            segment_count = count_audio_files(split_dir)

            added = segment_count - original_count

            expansion = (
                segment_count / original_count
                if original_count > 0 else 0
            )

            results[dataset_name][category] = {
                "original": original_count,
                "segments": segment_count,
                "added": added,
                "expansion_ratio": round(expansion, 2),
                "original_path": str(original_dir),
                "split_path": str(split_dir),
            }

            total_original += original_count
            total_segments += segment_count

            print(
                f"{dataset_name:<16}"
                f"{category:<12}"
                f"{original_count:>12,}"
                f"{segment_count:>12,}"
                f"{added:>12,}"
                f"{expansion:>13.2f}x"
            )

    total_added = total_segments - total_original
    total_expansion = (
        total_segments / total_original
        if total_original > 0 else 0
    )

    print("-" * 85)
    print(
        f"{'TOTAL':<16}"
        f"{'':<12}"
        f"{total_original:>12,}"
        f"{total_segments:>12,}"
        f"{total_added:>12,}"
        f"{total_expansion:>13.2f}x"
    )

    print("=" * 85)

    results["total"] = {
        "original": total_original,
        "segments": total_segments,
        "added": total_added,
        "expansion_ratio": round(total_expansion, 2),
    }
    # Results dictionary structure:
    # 
    # =====================================================================================
    #                     AUDIO DATASET INSPECTION
    # =====================================================================================
    # Dataset         Category        Original    Segments       Added     Expansion
    # -------------------------------------------------------------------------------------
    # Common Voice    easy              98,347     297,816     199,469         3.03x
    # Common Voice    hard               1,653       5,899       4,246         3.57x
    # LibriSpeech     easy             103,938     488,292     384,354         4.70x
    # LibriSpeech     hard                  76         384         308         5.05x
    # MUSAN           easy               1,590      44,794      43,204        28.17x
    # -------------------------------------------------------------------------------------
    # TOTAL                            205,604     837,185     631,581         4.07x
    # =====================================================================================

    return results
