'''
this file is used to run by the user | from this file many connections will be maintained 
'''
import os 
import sys 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import sklearn
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')
from missing_values.mean_median_mode import mean,median,mode
from cat_num.nominal import nominal_colms
from cat_num.odinal import odinal_cols
from vt.log_t import visualization,log_tr
from outliers.quantile import trimming,vis_out
from models.algos import checking
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pickle

class TRAINING:
    def __init__(self,path):
        try:
            self.df = pd.read_csv(path)
        except Exception as e:
            er_type,er_msg,er_li = sys.exc_info()
            print(f'Error Type : {er_type} -> Error Message {er_msg} in lineno : {er_li.tb_lineno()}')
        
    def preprocessing_data(self):
        try:
            # print(f'Null values in each feature [column]')
            # last 2 rows in the data we are going to remove 
            self.df = self.df.drop([150000,150001],axis=0)
            # checking MonthlyIncome and MonthlyIncome.1 has same data or not 
            # since both are same columns we can remove one column 
            self.df = self.df.drop(['MonthlyIncome.1'],axis=1)
            self.df['NumberOfDependents'] = pd.to_numeric(self.df['NumberOfDependents'])
            # print('-------------------------')
            # print(self.df.isnull().sum())
            self.X = self.df.iloc[: , :-1] # independent 
            self.y = self.df.iloc[: , -1] # dependent 

            self.X_train,self.X_test,self.y_train,self.y_test=train_test_split(self.X,self.y,test_size=0.1,random_state=42)
            print(f'Train data Len : {len(self.X_train),len(self.y_train)}')
            print(f'Test data Len : {len(self.X_test),len(self.y_test)}')
            
            self.c = []
            for i in self.X_train.columns:
                if self.X_train[i].isnull().sum() > 0:
                    print(f'Number of Null values in {i} -> {self.X_train[i].isnull().sum()}')
                    self.c.append(i) # Null value columns are appending to varibale c 
            print(f'columns which are having null values : {self.c}')
        except Exception as e:
            er_type,er_msg,er_li = sys.exc_info()
            print(f'Error Type : {er_type} -> Error Message {er_msg} in lineno : {er_li.tb_lineno()}')

    def handle_missing_data(self):
        try:
            for j in self.c:
                print(j)
                self.mean_sol = mean(self.X_train,j)
                self.median_sol = median(self.X_train,j)
                self.mode_sol = mode(self.X_train,j)
                self.X_train[j+'_mode'] = self.X_train[j].fillna(self.mode_sol)
                self.X_test[j+'_mode'] = self.X_test[j].fillna(self.mode_sol)
                self.X_train = self.X_train.drop([j],axis=1)
                self.X_test = self.X_test.drop([j],axis=1)

        except Exception as e:
            er_type,er_msg,er_li = sys.exc_info()
            print(f'Error Type : {er_type} -> Error Message {er_msg} in lineno : {er_li.tb_lineno()}')

    def divide_data_parts(self):
        self.X_train_num_cols = self.X_train.select_dtypes(exclude='object')
        self.X_train_cat_cols = self.X_train.select_dtypes(include='object')

        self.X_test_num_cols = self.X_test.select_dtypes(exclude='object')
        self.X_test_cat_cols = self.X_test.select_dtypes(include='object')

        self.X_train_cat_cols,self.X_test_cat_cols = nominal_colms(self.X_train_cat_cols,self.X_test_cat_cols)
        self.X_train_cat_cols = self.X_train_cat_cols.drop(['Gender','Region'],axis=1)
        self.X_test_cat_cols = self.X_test_cat_cols.drop(['Gender','Region'],axis=1)
        
        self.X_train_cat_cols,self.X_test_cat_cols = odinal_cols(self.X_train_cat_cols,self.X_test_cat_cols)
        self.X_train_cat_cols = self.X_train_cat_cols.drop(['Rented_OwnHouse','Occupation','Education'],axis=1)
        self.X_test_cat_cols = self.X_test_cat_cols.drop(['Rented_OwnHouse','Occupation','Education'],axis=1)


        self.X_train_num_cols,self.X_test_num_cols = log_tr(self.X_train_num_cols,self.X_test_num_cols)

        # trimming concepts 
        self.X_train_num_cols,self.X_test_num_cols=trimming(self.X_train_num_cols,self.X_test_num_cols)
        
        self.X_train_cat_cols.reset_index(drop=True, inplace=True)
        self.X_train_num_cols.reset_index(drop=True, inplace=True)
        
        self.X_test_cat_cols.reset_index(drop=True, inplace=True)
        self.X_test_num_cols.reset_index(drop=True, inplace=True)

        self.X_train_cleaned = pd.concat([self.X_train_num_cols,self.X_train_cat_cols],axis=1)
        self.X_test_cleaned = pd.concat([self.X_test_num_cols,self.X_test_cat_cols],axis=1)
        
        self.y_train_cleaned = self.y_train.map({'Good':1,'Bad':0}).astype(int)
        self.y_test_cleaned = self.y_test.map({'Good':1,'Bad':0}).astype(int)
        
    def model_building(self):
        trained_model = checking(self.X_train_cleaned,self.y_train_cleaned,self.X_test_cleaned,self.y_test_cleaned)
        # Testing with some input 
        print(self.X_train_cleaned.columns)
        if trained_model.predict([[1,0.4,27,2,5,12,11,8,54,1200,22,0,1,0,0,0,1,0,1,0,0]])[0] == 1:
            print('Good Customer')
        else:
            print('Bad Customer')

        # save the Model into pickle file 
        with open('credit_card.pkl','wb') as f:
            pickle.dump(trained_model,f)
        print(self.X_train_cleaned.columns)
    
    def prediction_real_values(self):
        pass
if __name__ == '__main__':
    try:
        trining_class_obj = TRAINING('C:\\Users\\DELL\\Downloads\\VT_Ml_Project\\creditcard.csv') # constructor will be called 
        trining_class_obj.preprocessing_data()
        trining_class_obj.handle_missing_data()
        trining_class_obj.divide_data_parts()
        trining_class_obj.model_building()
        trining_class_obj.prediction_real_values()
    except Exception as e:
        er_type,er_msg,er_li = sys.exc_info()
        print(f'Error Type : {er_type} -> Error Message {er_msg} in lineno : {er_li.tb_lineno()}')