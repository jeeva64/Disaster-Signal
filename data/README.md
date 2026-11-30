# Data Directory

This directory contains the **Hierarchical Disaster Tweet Classification Corpus (India + Nepal)**.

## Source
- **DOI**: 10.17632/psv6b4zy9f.1
- **License**: CC BY 4.0 (Attribution required)
- **Authors**: Sinha, U., Nath, B., Swain, K. (2026)
- **Platform**: Mendeley Data
- **Download**: https://data.mendeley.com/datasets/psv6b4zy9f/1

## Files (7 CSVs)

### Task 1: Disaster vs Non-Disaster Detection
| File | Rows | Description |
|------|------|-------------|
| `TweetMasterData.csv` | 33,369 | Nepal/CrisisLex collection |
| `INDIANTWEETMASTER.csv` | 17,000 | India collection (28 states + 8 UTs) |

**Schema**: `Tweet_id`, `Target` (0/1), `Tweet_text`

### Task 2: Disaster Type Classification
| File | Rows | Description |
|------|------|-------------|
| `TWEETDATASET( CLASS 0,1 AND 2).csv` | 15,435 | Nepal/CrisisLex |
| `INDIANTWEETDATASET.csv` | 13,600 | India |

**Schema**: `Tweet_id`, `Target` (0/1/2), `Tweet_text`
**Labels**: 0=non-disaster, 1=flood, 2=earthquake

### Task 3: Humanitarian Support Classification (5 Classes)
| File | Rows | Description |
|------|------|-------------|
| `NEPALEARTHQUAKE.csv` | 5,778 | Nepal earthquake tweets |
| `INDIANEARTHQUAKE.csv` | 9,200 | India earthquake tweets |
| `INDIANFLOOD.csv` | 7,200 | India flood tweets |

**Schema**: `Tweet_id`, `Tweet_text`, `Target`, `Help`, `State`, `City`, `Seismic_zone`
**Help Classes**:
1. Other useful information
2. Donations and volunteering
3. Sympathy and support
4. Food and Medicine
5. Infrastructure and utilities

## Data Characteristics
- **Text format**: Noisy, lowercased, social-media style
- **HTML entities**: `andamp` → `&`, `multi stop` → `...`
- **Missing punctuation**, informal abbreviations
- **Class imbalance** present in all tasks

## Usage
```python
from src.data_loader import DataLoader

loader = DataLoader("../dataset/dataset")  # or wherever you extract the zip
df1, df2 = loader.load_task1_data()
df_combined = loader.load_task1_data(combine=True)
```

## Attribution
When using this dataset, cite:
> Sinha, Ujjwal; Nath, Basudev; Swain, Kaliprasanna (2026). *Hierarchical Disaster Tweet Classification Corpus (India + Nepal)*. Mendeley Data, V1. DOI: 10.17632/psv6b4zy9f.1