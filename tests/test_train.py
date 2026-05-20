import os

from src.train import train_model

def test_model_training():

    accuracy = train_model()

    assert accuracy >= 0.5

    assert os.path.exists("models/spam_model.pkl")