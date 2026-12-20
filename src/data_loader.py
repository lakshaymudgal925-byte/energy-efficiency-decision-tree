"""Download and standardize the UCI Enerary Efficiency dataset."""
import pandas as pd 

from ucimlrepo import fetch_ucirepo

from src.config import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMNS, create_project_dirs

def load_from_uci() -> pd.DataFrame:
    """Fetch UCI dataset 242 ans return a single, named dataframe."""
    
    dataset = fetch_ucirepo(id = 242)
    feature = dataset.data.features.copy()
    target = dataset.data.targets.copy()
    
    #UCI original columns are x12-x8 and y1 y2. give time readable names.
    
    feature.columns = FEATURE_COLUMNS
    target.columns = TARGET_COLUMNS
    return pd.concat([feature, target], axis = 1)


def main():
    create_project_dirs()
    if DATA_PATH.exists():
        print(f"Dataset already exists :{DATA_PATH}")
        return
    
    print("Download Energy Efficiency datset from UCI (dataser ID = 242)...")
    df = load_from_uci()
    df.to_csv(DATA_PATH, index = False)
    print(f"Saved {len(df)} rows to : {DATA_PATH}")
    print(f"Columns: {list(df.columns)}")
    
    if __name__ == '__main__':
        main()
        