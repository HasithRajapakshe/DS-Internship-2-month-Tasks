# rainforcement.py
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_rf_model(x_train, x_test, y_train, y_test):

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

    rf_model.fit(x_train, y_train)

    y_pred = rf_model.predict(x_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    return accuracy * 100
