import sys
sys.path.insert(0, "src")
import numpy as np
from sklearn.model_selection import train_test_split
from model import make_data, make_pipeline
from train import choose_threshold

def test_generator_shape():
    data = make_data(200)
    assert data.shape[0] == 200
    assert "default" in data

def test_pipeline_predicts_probabilities():
    data = make_data(400)
    X, y = data.drop(columns="default"), data.default
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    model = make_pipeline().fit(Xtr, ytr)
    probabilities = model.predict_proba(Xte)[:, 1]
    assert len(probabilities) == len(yte)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

def test_threshold_is_valid():
    threshold = choose_threshold(np.array([0, 1, 0, 1]), np.array([.1, .8, .2, .7]))
    assert .05 <= threshold <= .80
