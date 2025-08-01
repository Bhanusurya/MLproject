import numpy as np 
import pickle
import flask
from flask import render_template
from flask import Flask,request
import numpy as np 
import pandas as pd 
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
app = Flask(__name__)


model = pickle.load(open('credit_card.pkl','rb'))

@app.route('/')
def fun():
    return render_template('index.html')

@app.route('/predict' , methods = ['GET', 'POST'])
def predict():
    int_features = [x for x in request.form.values()]
    final_features = [np.array(int_features)]
    prediction = model.predict(final_features)

    output = prediction[0]

    if output == 0:
        return render_template('index.html', prediction_text = 'Bad Customer')
    else:
        return render_template('index.html', prediction_text = 'Good Customer')

if __name__ == "__main__":
    app.run(debug=True)
