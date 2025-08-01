from sklearn.preprocessing import OrdinalEncoder
import pandas as pd 
od_en = OrdinalEncoder()


def odinal_cols(data,data_test):
    od_en.fit(data[['Rented_OwnHouse','Occupation','Education']])
    s = od_en.transform(data[['Rented_OwnHouse','Occupation','Education']])
    s_t = od_en.transform(data_test[['Rented_OwnHouse','Occupation','Education']])
    c = []
    for i in range(len(od_en.categories_)):
        for j in od_en.categories_[i]:
            c.append(j)
    data.reset_index(drop=True, inplace=True)
    data_test.reset_index(drop=True, inplace=True)
    f = pd.DataFrame(data=s,columns=['Rented_OwnHouse_re','Occupation_re','Education_re'])
    f_t = pd.DataFrame(data=s_t,columns=['Rented_OwnHouse_re','Occupation_re','Education_re'])
    data = pd.concat([data,f],axis=1)
    data_test = pd.concat([data_test,f_t],axis=1)
    return data,data_test