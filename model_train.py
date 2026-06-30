# model_train.py
import pandas as pd
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Load Training Data
train_df=pd.read_csv('loan_train.csv')

# Features and Target
features =['Age','Annual_Income','Credit_Score','Loan_Amount',
           'Employment_Years','Debt_To_Income_Ratio','Dependents']

x_train = train_df[features]
y_train = train_df['Approved']

# Scaler features 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(x_train)

# Train KNN (K=7)
knn=KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train_scaled,y_train)

# Save the model and scaler
with open('knn_model.pkl','wb') as f:
    pickle.dump(knn,f)

with open('scaler.pkl','wb') as f:
    pickle.dump(scaler,f)


print("Model and scaler saved : knn_model.pkl,scaler.pkl")