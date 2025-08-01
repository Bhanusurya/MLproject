import numpy as np 
import pandas as pd 
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

Model_accs = []

def knn(X_train,y_train,X_test,y_test):
    global knn_reg
    knn_reg = KNeighborsClassifier(n_neighbors=5)
    knn_reg.fit(X_train,y_train)
    y_test_pred = knn_reg.predict(X_test)
    print(f'KNN Test Accuracy : {accuracy_score(y_test,y_test_pred)}')
    Model_accs.append(accuracy_score(y_test,y_test_pred))


def nb(X_train,y_train,X_test,y_test):
    global nb_reg
    nb_reg = GaussianNB()
    nb_reg.fit(X_train,y_train)
    y_test_pred = nb_reg.predict(X_test)
    print(f'Naive Bayes Test Accuracy : {accuracy_score(y_test,y_test_pred)}')
    Model_accs.append(accuracy_score(y_test,y_test_pred))


def lr(X_train,y_train,X_test,y_test):
    global lr_reg
    lr_reg = LogisticRegression()
    lr_reg.fit(X_train,y_train)
    y_test_pred = lr_reg.predict(X_test)
    print(f'LR Test Accuracy : {accuracy_score(y_test,y_test_pred)}')
    Model_accs.append(accuracy_score(y_test,y_test_pred))


def dt(X_train,y_train,X_test,y_test):
    global dt_reg
    dt_reg = DecisionTreeClassifier()
    dt_reg.fit(X_train,y_train)
    y_test_pred = dt_reg.predict(X_test)
    print(f'DT Test Accuracy : {accuracy_score(y_test,y_test_pred)}')
    Model_accs.append(accuracy_score(y_test,y_test_pred))


def rf(X_train,y_train,X_test,y_test):
    global rf_reg
    rf_reg = RandomForestClassifier(n_estimators=11)
    rf_reg.fit(X_train,y_train)
    y_test_pred = rf_reg.predict(X_test)
    print(f'RF Test Accuracy : {accuracy_score(y_test,y_test_pred)}')
    Model_accs.append(accuracy_score(y_test,y_test_pred))


def checking(X_train,y_train,X_test,y_test):
    print('-----------knn---------------')
    knn(X_train,y_train,X_test,y_test)
    print('-----------naive Bayes---------------')
    nb(X_train,y_train,X_test,y_test)
    print('-----------Logistic Regression---------------')
    lr(X_train,y_train,X_test,y_test)
    print('-----------Decision Tree---------------')
    dt(X_train,y_train,X_test,y_test)
    print('-----------Random Forest---------------')
    rf(X_train,y_train,X_test,y_test)
    print('-------------High Accuracy Model-------------')
    print(Model_accs)
    print(max(Model_accs))
    if Model_accs.index(max(Model_accs)) == 0:
        return knn_reg
    elif Model_accs.index(max(Model_accs)) == 1:
        return nb_reg
    elif Model_accs.index(max(Model_accs)) == 2:
        return lr_reg
    elif Model_accs.index(max(Model_accs)) == 3:
        return dt_reg
    else:
        return rf_reg

    

    

