"""
Data loading utilities for the Hierarchical Disaster Tweet Classification Corpus.

This module handles loading and basic validation of all 7 CSV files
from the India+Nepal disaster tweet dataset.
"""

from pathlib import Path
from typing import Dict, Tuple, List, Optional
import re
import pandas as pd
import numpy as np


# Expected schemas for each file
EXPECTED_SCHEMAS = {
    'TweetMasterData.csv': ['Tweet_id', 'Target', 'Tweet_text'],
    'INDIANTWEETMASTER.csv': ['Tweet_id', 'Target', 'Tweet_text'],
    'TWEETDATASET( CLASS 0,1 AND 2).csv': ['Tweet_id', 'Target', 'Tweet_text'],
    'INDIANTWEETDATASET.csv': ['Tweet_id', 'Target', 'Tweet_text'],
    'NEPALEARTHQUAKE.csv': ['Tweet_id', 'Tweet_text', 'Target', 'Help'],
    'INDIANEARTHQUAKE.csv': ['Tweet_id', 'Tweet_text', 'Target', 'Help', 'State', 'City', 'Seismic_zone'],
    'INDIANFLOOD.csv': ['Tweet_id', 'Tweet_text', 'Target', 'Help', 'State', 'City', 'Seismic_zone'],
}

# Task mapping
FILE_TO_TASK = {
    'TweetMasterData.csv': 1,
    'INDIANTWEETMASTER.csv': 1,
    'TWEETDATASET( CLASS 0,1 AND 2).csv': 2,
    'INDIANTWEETDATASET.csv': 2,
    'NEPALEARTHQUAKE.csv': 3,
    'INDIANEARTHQUAKE.csv': 3,
    'INDIANFLOOD.csv': 3,
}

# Expected label ranges
EXPECTED_LABELS = {
    1: {0, 1},           # Task 1: non-disaster, disaster
    2: {0, 1, 2},        # Task 2: non-disaster, flood, earthquake
    3: {                  # Task 3: 5 humanitarian classes
        'Other useful information',
        'Donations and volunteering',
        'Sympathy and support',
        'Food and Medicine',
        'Infrastructure and utilities'
    }
}


class DataLoader:
    """Loads and validates the disaster tweet dataset files."""
    
    def __init__(self, data_dir: str = "dataset/dataset"):
        self.data_dir = Path(data_dir)
        self._data_cache: Dict[str, pd.DataFrame] = {}
    
    def list_files(self) -> List[str]:
        """Return list of available CSV files."""
        return [f.name for f in self.data_dir.glob("*.csv")]
    
    def load_file(self, filename: str, use_cache: bool = True) -> pd.DataFrame:
        """Load a single CSV file with validation."""
        if use_cache and filename in self._data_cache:
            return self._data_cache[filename].copy()
        
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        df = pd.read_csv(filepath)
        
        # Validate schema
        expected_cols = EXPECTED_SCHEMAS.get(filename, [])
        if expected_cols:
            missing = set(expected_cols) - set(df.columns)
            extra = set(df.columns) - set(expected_cols)
            if missing:
                raise ValueError(f"{filename}: Missing expected columns: {missing}")
            if extra:
                print(f"Warning: {filename} has extra columns: {extra}")
        
        # Validate labels
        task = FILE_TO_TASK.get(filename)
        if task:
            self._validate_labels(df, filename, task)
        
        if use_cache:
            self._data_cache[filename] = df.copy()
        
        return df
    
    @staticmethod
    def _normalize_for_dedupe(text: str) -> str:
        """Normalize text so whitespace/case variants collapse to one row."""
        if not isinstance(text, str):
            return ""
        return re.sub(r'\s+', ' ', text.lower()).strip()

    def _dedupe(self, df: pd.DataFrame, label_col: str, text_col: str = 'Tweet_text') -> pd.DataFrame:
        """
        Remove empty and duplicate tweets, keeping the first occurrence.

        Duplicates are detected on whitespace-normalized, lowercased text.
        Conflicting labels within a duplicate group are reported, not hidden.
        """
        before = len(df)
        df = df.copy()
        df = df[df[text_col].astype(str).str.strip() != ""]

        df['_dedupe_key'] = df[text_col].map(self._normalize_for_dedupe)
        if label_col in df.columns:
            conflicts = df.groupby('_dedupe_key')[label_col].nunique()
            n_conflicts = int((conflicts > 1).sum())
        else:
            n_conflicts = 0

        df = df.drop_duplicates(subset='_dedupe_key', keep='first')
        df = df.drop(columns=['_dedupe_key']).reset_index(drop=True)

        removed = before - len(df)
        if removed:
            print(f"Deduplication: removed {removed} rows ({before} -> {len(df)})")
        if n_conflicts:
            print(f"Warning: {n_conflicts} duplicate-text groups had conflicting labels")
        return df

    def _validate_labels(self, df: pd.DataFrame, filename: str, task: int):
        """Validate label values match expectations."""
        if task in [1, 2]:
            target_col = 'Target'
            if target_col not in df.columns:
                return
            unique_labels = set(df[target_col].unique())
            expected = EXPECTED_LABELS[task]
            unexpected = unique_labels - expected
            if unexpected:
                print(f"Warning: {filename} has unexpected Target labels: {unexpected}")
        elif task == 3:
            help_col = 'Help'
            if help_col not in df.columns:
                return
            unique_labels = set(df[help_col].unique())
            expected = EXPECTED_LABELS[3]
            unexpected = unique_labels - expected
            if unexpected:
                print(f"Warning: {filename} has unexpected Help labels: {unexpected}")
    
    def load_task1_data(self, combine: bool = False, dedupe: bool = True) -> Tuple[pd.DataFrame, ...] | pd.DataFrame:
        """
        Load Task 1 (disaster vs non-disaster) data.

        Args:
            combine: If True, return combined DataFrame with 'source' column.
                    If False, return tuple of (tweetmaster, indianmaster).
            dedupe: Drop empty and duplicate tweets before returning.
        """
        df1 = self.load_file('TweetMasterData.csv')
        df1['source'] = 'nepal_crisislex'

        df2 = self.load_file('INDIANTWEETMASTER.csv')
        df2['source'] = 'india'

        if combine:
            combined = pd.concat([df1, df2], ignore_index=True)
            return self._dedupe(combined, 'Target') if dedupe else combined
        if dedupe:
            df1 = self._dedupe(df1, 'Target')
            df2 = self._dedupe(df2, 'Target')
        return df1, df2
    
    def load_task2_data(self, combine: bool = False, dedupe: bool = True) -> Tuple[pd.DataFrame, ...] | pd.DataFrame:
        """
        Load Task 2 (disaster type: flood/earthquake) data.

        Args:
            combine: If True, return combined DataFrame with 'source' column.
            dedupe: Drop empty and duplicate tweets before returning.
        """
        df1 = self.load_file('TWEETDATASET( CLASS 0,1 AND 2).csv')
        df1['source'] = 'nepal_crisislex'

        df2 = self.load_file('INDIANTWEETDATASET.csv')
        df2['source'] = 'india'

        if combine:
            combined = pd.concat([df1, df2], ignore_index=True)
            return self._dedupe(combined, 'Target') if dedupe else combined
        if dedupe:
            df1 = self._dedupe(df1, 'Target')
            df2 = self._dedupe(df2, 'Target')
        return df1, df2
    
    def load_task3_data(self, combine: bool = False, dedupe: bool = True) -> Tuple[pd.DataFrame, ...] | pd.DataFrame:
        """
        Load Task 3 (humanitarian support classes) data.

        Args:
            combine: If True, return combined DataFrame with 'source' and 'disaster_type' columns.
            dedupe: Drop empty and duplicate tweets before returning.
        """
        df_nepal_eq = self.load_file('NEPALEARTHQUAKE.csv')
        df_nepal_eq['source'] = 'nepal'
        df_nepal_eq['disaster_type'] = 'earthquake'

        df_india_eq = self.load_file('INDIANEARTHQUAKE.csv')
        df_india_eq['source'] = 'india'
        df_india_eq['disaster_type'] = 'earthquake'

        df_india_flood = self.load_file('INDIANFLOOD.csv')
        df_india_flood['source'] = 'india'
        df_india_flood['disaster_type'] = 'flood'

        if combine:
            combined = pd.concat([df_nepal_eq, df_india_eq, df_india_flood], ignore_index=True)
            return self._dedupe(combined, 'Help') if dedupe else combined
        if dedupe:
            df_nepal_eq = self._dedupe(df_nepal_eq, 'Help')
            df_india_eq = self._dedupe(df_india_eq, 'Help')
            df_india_flood = self._dedupe(df_india_flood, 'Help')
        return df_nepal_eq, df_india_eq, df_india_flood
    
    def get_summary_stats(self) -> Dict:
        """Get summary statistics for all loaded files."""
        stats = {}
        for filename in self.list_files():
            df = self.load_file(filename)
            stats[filename] = {
                'rows': len(df),
                'columns': list(df.columns),
                'missing_values': df.isnull().sum().to_dict(),
                'duplicates': df.duplicated().sum(),
            }
            if 'Target' in df.columns:
                stats[filename]['target_distribution'] = df['Target'].value_counts().to_dict()
            if 'Help' in df.columns:
                stats[filename]['help_distribution'] = df['Help'].value_counts().to_dict()
        return stats


def load_all_data(data_dir: str = "dataset/dataset") -> Dict[str, pd.DataFrame]:
    """Convenience function to load all files at once."""
    loader = DataLoader(data_dir)
    data = {}
    for filename in loader.list_files():
        data[filename] = loader.load_file(filename)
    return data


if __name__ == "__main__":
    # Quick test
    loader = DataLoader()
    print("Available files:", loader.list_files())
    print("\nLoading all data...")
    all_data = load_all_data()
    for name, df in all_data.items():
        print(f"\n{name}: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        if 'Target' in df.columns:
            print(f"  Target dist: {df['Target'].value_counts().to_dict()}")
        if 'Help' in df.columns:
            print(f"  Help dist: {df['Help'].value_counts().to_dict()}")