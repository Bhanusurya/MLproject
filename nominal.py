from sklearn.preprocessing import OneHotEncoder
import pandas as pd
one_hot = OneHotEncoder(handle_unknown='ignore')




def nominal_colms(data,data_test):
    one_hot.fit(data[['Gender','Region']])
    s = one_hot.transform(data[['Gender','Region']]).toarray()
    s_t = one_hot.transform(data_test[['Gender','Region']]).toarray()
    c = []
    for i in range(len(one_hot.categories_)):
        for j in one_hot.categories_[i]:
            c.append(j)
    data.reset_index(drop=True, inplace=True)
    data_test.reset_index(drop=True, inplace=True)
    f = pd.DataFrame(data=s,columns=c)
    f_t = pd.DataFrame(data=s_t,columns=c)
    data = pd.concat([data,f],axis=1)
    data_test = pd.concat([data_test,f_t],axis=1)
    return data,data_test