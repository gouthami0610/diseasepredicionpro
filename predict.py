import tensorflow as tf
import joblib
import numpy as np
heart_model=tf.keras.models.load_model("heart_model.h5")
scalar_model=joblib.load("heart_scaler.pk1")

def predict_heart_disease(feautures: list):
    data=np.array([feautures])
    data_sacled=scalar_model.transform(data)
    pred=heart_model.predict(data_sacled)
    return float(pred[0][0])
