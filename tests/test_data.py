from src.data import load_data

def test_dataset_schema_and_target():
    df = load_data()
    assert len(df) == 12000
    assert "Converted" in df.columns
    assert set(df["Converted"].unique()).issubset({0, 1})
