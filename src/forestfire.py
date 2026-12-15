import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score

#from sklearn.externals import joblib
df = pd.read_csv("Forest_fire.csv")
print(df.shape)
print(df.columns)
print(df.head())
print(df.describe())
print(df.corr())
df = df.drop_duplicates()
print(df.shape)
print(df.isnull().sum())
df = df.dropna()
print(df.isnull().sum())

y = df.Fire_Occurrence

X = df.drop("Fire_Occurrence", axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=10)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

model1 = LogisticRegression()
model2 = RandomForestClassifier(n_estimators=100)
model3 = KNeighborsClassifier(n_neighbors=3)
model4 = SVC()
model5 = GaussianNB()
model6 = DecisionTreeClassifier()


#training

model1.fit(X_train, y_train)
model2.fit(X_train, y_train)
model3.fit(X_train, y_train)
model4.fit(X_train, y_train)
model5.fit(X_train, y_train)
model6.fit(X_train, y_train)

#test

y_pred1 = model1.predict(X_test)
y_pred2 = model2.predict(X_test)
y_pred3 = model3.predict(X_test)
y_pred4 = model4.predict(X_test)
y_pred5 = model5.predict(X_test)
y_pred6 = model6.predict(X_test)

acc1 = accuracy_score(y_test, y_pred1)
print("Accuracy of LogisticRegression is {:.2f}%".format(acc1*100))

acc2 = accuracy_score(y_test, y_pred2)
print("Accuracy of RandomForestClassifier is {:.2f}%".format(acc2*100))

acc3 = accuracy_score(y_test, y_pred3)
print("Accuracy of KNeighnorsClassifier is {:.2f}%".format(acc3*100))

acc4 = accuracy_score(y_test, y_pred4)
print("Accuracy of SVC is {:.2f}%".format(acc4*100))

acc5 = accuracy_score(y_test, y_pred5)
print("Accuracy of GaussianNB is {:.2f}%".format(acc5*100))

acc6 = accuracy_score(y_test, y_pred6)
print("Accuracy of DecisionTreeClassifier is {:.2f}%".format(acc6*100))




import joblib
joblib.dump(model1, "forest_fire.pkl")
final_model = joblib.load("forest_fire.pkl")
pred = final_model.predict(X_test)

acc = accuracy_score(y_test, pred)
print("Accuracy of Final Model is {:.2f}%".format(acc*100))
