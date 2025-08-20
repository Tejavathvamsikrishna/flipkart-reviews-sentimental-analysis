from flask import Flask, render_template, request
import joblib
import re  # For regex validation

# Load the saved model and TF-IDF vectorizer
model = joblib.load('logistic_model.pkl')
tfidf = joblib.load('tfidf.pkl')

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        review = request.form['review']
        
        # Backend validation for input: Check if the input contains non-letter characters
        if not re.match("^[a-zA-Z\s]+$", review):
            return render_template('index.html', prediction_text='Invalid input: Please enter a review containing only letters and spaces.')

        try:
            # Process the input if valid
            review_vectorized = tfidf.transform([review]).toarray()
            prediction = model.predict(review_vectorized)
            sentiment = 'Positive' if prediction[0] == 1 else 'Negative'
            return render_template('index.html', prediction_text=f'Sentiment: {sentiment}')
        except Exception as e:
            return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)
