# ML Practice Projects

Jupyter notebook projects covering exploratory data analysis, data preprocessing, feature engineering, visualization, and predictive modeling.

## Projects

| Project | Methods | Results |
|---|---|---|
| [Fashion MNIST CNN](CNN/main.ipynb) | Pandas, NumPy, perceptron, dense ANN, convolutional neural network, dropout | CNN reached **98.89% accuracy** |
| [Emotion Classification](Emotions%20Classification/main.ipynb) (**[Live Demo](https://emotions-classifier-nlp.streamlit.app/)**) | TF-IDF, Logistic Regression | **84.13% accuracy** |
| [Heart Disease](Heart%20Disease/heart.ipynb) (**[Live Demo](https://heart-disease-predictor-knn.streamlit.app/)**) | EDA, zero-value mean imputation, one-hot encoding, StandardScaler, Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree, SVM | **85.33% accuracy** (KNN, deployed), 86.41% (Logistic Regression), 85.87% (SVM), 84.78% (Naive Bayes), 80.98% (Decision Tree) |
| [Insurance Charges](Insurance%20Price/insurance.ipynb) | Pandas, Seaborn, data cleaning, feature engineering, scaling, chi-square testing | In progress |
| [Ford Car Prices](Ford%20Car%20Price%20Prediction/main.ipynb) | EDA, LabelEncoder, StandardScaler, Linear Regression | **84.64% R²** |
| [Screen Time & Study](Screen%20Time%20&%20Study%20Prediction/main.ipynb) | EDA, train/test split, Linear Regression, KNN Regressor, feature scaling, sample predictions | **69.53% R²** (KNN), 56.85% R² (Linear Regression) |
| [Titanic Survival](Titanic%20Survival%20Classifier/main.ipynb) | EDA, missing-value handling, LabelEncoder, StandardScaler, Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree, SVM, 5-fold cross-validation | **81.46% accuracy** (SVM), 80.00% (Logistic Regression), 79.78% (Decision Tree), 78.65% (KNN), 75.28% (Naive Bayes); 82.79% mean 5-fold SVM accuracy |
| [Iris Flower Classification](Iris%20Flower%20Classification/main.ipynb) | KNN, SVM, Random Forest, AdaBoost, Gradient Boosting, XGBoost, GridSearchCV, RandomizedSearchCV, 5-fold cross-validation | **100% test accuracy (Overfit)** (KNN, SVM, Random Forest); 98.00% best GridSearchCV accuracy; 96.00% mean 5-fold Gradient Boosting accuracy, 95.33% (XGBoost), 93.33% test accuracy (AdaBoost) |
| Unsupervised Learning: [K-Means](Unsupervised%20Learning/kmeans.ipynb), [DBSCAN](Unsupervised%20Learning/dbscan.ipynb), [PCA dimensionality reduction](Unsupervised%20Learning/dreduction.ipynb) | Synthetic blob and moon datasets, StandardScaler, K-Means, elbow method, DBSCAN, PCA (5D-to-2D projection), cluster visualization | Cluster visualizations and a 2D PCA projection; no supervised accuracy metric |


## Tools

Python, Jupyter, NumPy, pandas, Matplotlib, Seaborn, scikit-learn, TensorFlow/Keras, XGBoost, SciPy, NLTK, Streamlit, and joblib.
