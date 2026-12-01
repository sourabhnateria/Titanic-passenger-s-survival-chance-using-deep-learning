import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle


st.title("Titanic Survival Prediction")

pclass=st.slider("Enter the passenger class ", 1, 3 )
sex=st.selectbox("Select the gender of the passenger", ["male", "female"])
sibsp=st.slider("Enter the number of siblings/spouses aboard", 0, 8)
parch=st.slider("Enter the number of parents/children aboard", 0, 6)
fare=st.slider("Enter the fare paid for the ticket", 0.0, 500.0)
embarked=st.selectbox("Enter the Passenger's station from where they started the journey", ["Cherbourg", "Queenstown", "Southampton"])

data=pd.DataFrame({'Pclass':[pclass], 'Sex':[sex], 'SibSp':[sibsp], 'Parch':[parch], 'Fare':[fare], 'Embarked':[embarked]})


model=load_model('model.h5')

with open('label_encoder.pkl', 'rb') as f:
    label_encoder=pickle.load(f)

with open('onehot_encoder.pkl', 'rb') as f:
    onehot=pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler=pickle.load(f)
    
data[['Sex']]=label_encoder.transform(data[['Sex']])
embarked=onehot.transform(data[['Embarked']])
embarked=pd.DataFrame(embarked, columns=onehot.get_feature_names_out())

data=pd.concat([data.drop(columns=['Embarked']), embarked], axis=1)
data[['Pclass','SibSp','Parch','Fare']]=scaler.transform(data[['Pclass','SibSp','Parch','Fare']])

y=model.predict(data)
y=y[0][0]

def Chance(y):
    if y>0.5:
        return "The passenger is likely to survive."
    else:
        return "The passenger is not likely to survive."

if st.button("Predict Survival"):
    st.write(f"Survival Probability: {y:.2f}")
    st.write(Chance(y))
