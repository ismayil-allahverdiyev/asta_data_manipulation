# Identifying dataset to a specified size, ensuring that all hard negatives are included in the sample and the rest of the sample is filled with easy negatives.
import pandas as pd


def identifying_dataset(
    dataset: pd.DataFrame, sample_size: int, random_state: int = 42
) -> dict:
    hard_negatives_dataset = dataset[dataset["type"] == 1]
    
    total_hard_negatives = len(hard_negatives_dataset)
    total_easy_negatives = sample_size - total_hard_negatives
    
    """
    Samples a dataset to a specified size.

    Args:
        dataset (pd.DataFrame): The dataset to sample.
        sample_size (int): The number of samples to select.
        random_state (int): Random seed for reproducibility.

    Returns:
        dict: A dictionary containing the sampled dataset and counts of hard and easy negatives.
    """
    if sample_size > len(dataset):
        raise ValueError("Sample size cannot be larger than the dataset size.")

    easy_negatives_dataset = dataset[dataset["type"] == 0].sample(n=total_easy_negatives, random_state=random_state)
    
    return {
        "sampled_dataset": pd.concat([hard_negatives_dataset, easy_negatives_dataset]),
        "hard_negatives": hard_negatives_dataset,
        "easy_negatives": easy_negatives_dataset,
    }