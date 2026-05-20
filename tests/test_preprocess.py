from src.preprocess import load_data

def test_load_data():

    data = load_data("data/emails.csv")

    assert data is not None
    assert len(data) > 0