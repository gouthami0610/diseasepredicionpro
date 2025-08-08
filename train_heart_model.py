import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib    #to crate model
df=pd.read_csv("heart.csv")
x=df.drop('target',axis=1)
y=df['target']

scalar=StandardScaler()
x_scaled=scalar.fit_transform(x)
joblib.dump(scalar,"heart_scaler.pk1")

#train,test
x_train,x_test,y_train,y_test=train_test_split(x_scaled,y,test_size=0.2)
model=tf.keras.Sequential([
tf.keras.layers.Dense(32,activation='relu',input_shape=(x.shape[1],)),
tf.keras.layers.Dense(16,activation='relu'),
tf.keras.layers.Dense(1,activation='sigmoid')])

model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
model.fit(x_train,y_train,epochs=25,batch_size=16)
model.save("heart_model.h5")  #.h5 tensorflow