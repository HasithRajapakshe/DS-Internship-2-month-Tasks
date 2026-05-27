# data_prep.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def get_loan_data(csv_path):
    df = pd.read_csv(csv_path)

    SELECTED_COLUMNS = ['income', 'credit_score',
                        'loan_amount', 'loan_approved']
    df = df[SELECTED_COLUMNS]

    x = df[['income', 'credit_score', 'loan_amount']].values
    y = df['loan_approved'].values.astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return x_train, x_test, y_train, y_test
