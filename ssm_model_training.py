# Training with the best parameters

from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import pearsonr
from sklearn.svm import SVR

import pickle

svr = SVR(kernel='rbf', C=10, gamma=0.001, epsilon=0.1).fit(X_train, y_train)
y_pred = svr.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", mae)
r2 = r2_score(y_test, y_pred)
print(f"R-squared score: {r2}")
pearson_coeff = pearsonr(y_test, y_pred)
print(f"Pearson correlation coefficient: {pearson_coeff[0]}")

with open('result/svm_model.pkl', 'wb') as f:
    pickle.dump(svr, f)

results = {
    "mae": mae,
    "r2": r2,
    "pearson": pearson_coeff[0]
}

with open('result/test_result.pkl', 'wb') as f:
    pickle.dump(results, f)
