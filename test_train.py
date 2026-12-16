# unit test untuk train.py
import pytest
from sklearn.metrics import f1_score

from train import load_data, split_data, train_model


# load data dan latih model sekali untuk semua test
@pytest.fixture(scope="module")
def trained():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    return X, X_test, y_test, model


# cek data punya 5 fitur dan 10.000 baris
def test_data_shape(trained):
    X = trained[0]
    assert X.shape == (10000, 5)


# cek data tidak punya nilai kosong
def test_no_missing_values(trained):
    X = trained[0]
    assert X.isnull().sum().sum() == 0


# cek panjang prediksi sama dengan data testing dan isinya hanya 0 atau 1
def test_prediction_output(trained):
    _, X_test, _, model = trained
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(X_test)
    assert set(y_pred).issubset({0, 1})


# cek F1 score minimal 0.70
def test_f1_score(trained):
    _, X_test, y_test, model = trained
    y_pred = model.predict(X_test)
    assert f1_score(y_test, y_pred) >= 0.70
