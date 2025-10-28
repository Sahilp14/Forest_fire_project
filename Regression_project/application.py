import pickle
import os
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
# from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app = application

# ✅ Build absolute paths to the model files
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'models', 'elasticcv.pkl')
scaler_path = os.path.join(BASE_DIR, 'models', 'scaler.pkl')

# ✅ Load the trained model and scaler
elasticcv_model = pickle.load(open(model_path, 'rb'))
Standard_scaler = pickle.load(open(scaler_path, 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET','POST'])
def predict_datapoint():
    if request.method == 'POST':
        Temprature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        new_data_scaled=Standard_scaler.transform([[Temprature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])

        result = elasticcv_model.predict(new_data_scaled)

        return render_template('home.html', results=result[0])
        
    else:
        return render_template('home.html')

if __name__=='__main__':
    app.run(host="0.0.0.0")


