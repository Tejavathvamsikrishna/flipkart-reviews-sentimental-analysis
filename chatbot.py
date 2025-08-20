import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
data = pd.read_csv('symptom_disease.csv')

# Separate features (symptoms) and target (disease)
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Encode the disease labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build the model
model = Sequential()
model.add(Dense(128, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(len(np.unique(y)), activation='softmax'))

# Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=50, batch_size=10, validation_data=(X_test, y_test))

# Symptom prediction function
symptom_columns = list(data.columns[:-1])

def predict_disease(input_symptoms):
    input_vector = [0] * len(symptom_columns)
    for symptom in input_symptoms:
        if symptom in symptom_columns:
            index = symptom_columns.index(symptom)
            input_vector[index] = 1
    prediction = model.predict(np.array([input_vector]))
    predicted_disease = label_encoder.inverse_transform([np.argmax(prediction)])
    return predicted_disease[0]

# Command-line interface (CLI)
def chatbot():
    print("Hello! I am your medical assistant.")
    print("Please tell me your symptoms from the following list:")
    print(", ".join(symptom_columns))
    
    while True:
        user_input = input("Enter your symptoms separated by a comma (or type 'exit' to quit): ").lower()
        if user_input == 'exit':
            print("Goodbye! Stay healthy!")
            break
        user_symptoms = user_input.split(", ")
        predicted_disease = predict_disease(user_symptoms)
        print(f"Based on your symptoms, you may have: {predicted_disease}\n")

# Run the chatbot
if __name__ == "__main__":
    chatbot()
