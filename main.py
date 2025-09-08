from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import io
import base64
import os

app = Flask(__name__)

# Secret key for session management
app.config['SECRET_KEY'] = 'f34a4b1f2e3d4f8279a6c7f8a7e9d6b2'

# SQLAlchemy configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize the database
db = SQLAlchemy(app)

# Initialize Login Manager
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Create a User model for the database
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

# User loading function
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Home route (Landing page for non-logged-in users)
@app.route('/')
def home():
    return render_template('home.html')

# Index route (Dashboard after login)
@app.route('/index', methods=['GET'])
@login_required
def index():
    return render_template('index.html')  # Render index.html after login

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        user = User.query.filter_by(username=username).first()

        if user and user.password == password:
            login_user(user)
            return redirect(url_for('index'))  # Redirect to index.html after successful login
        else:
            flash('Login Unsuccessful. Please check username and password', 'danger')

    return render_template('login.html')  # Render login page

# Register route
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # Check if user already exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists. Please choose another one.', 'danger')
        else:
            # Create new user
            new_user = User(username=username, password=password)
            db.session.add(new_user)
            db.session.commit()
            flash('Account created successfully! You can now login.', 'success')
            return redirect(url_for('login'))

    return render_template('register.html')  # Render register page

# Logout route
@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))  # Redirect to home (home.html) after logout

# Route for Linear Regression model prediction
@app.route('/linear_regression', methods=['GET', 'POST'])
@login_required
def linear_regression():
    return render_template('linear_regression.html')

# Route for Random Forest model prediction
@app.route('/random_forest', methods=['GET', 'POST'])
@login_required
def random_forest():
    return render_template('random_forest.html')

# Route for KNN model prediction
@app.route('/knn', methods=['GET', 'POST'])
@login_required
def knn():
    return render_template('knn.html')

# Route for Logistic Regression model prediction
@app.route('/logistic_regression', methods=['GET', 'POST'])
@login_required
def logistic_regression():
    return render_template('logistic_regression.html')

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        input_data = get_user_input(request)
        model = joblib.load('cancer_model_best.joblib')  # Load the pre-trained model
        
        # Get the model's prediction (assuming binary classification: 0 or 1)
        prediction = model.predict(input_data)
        
        # Convert prediction to a readable format
        if prediction[0] == 1:  # Positive prediction (1)
            prediction_message = "Positive"
            color = 'red'  # Red for risk
        else:  # Negative prediction (0)
            prediction_message = "Negative"
            color = 'green'  # Green for healthy

        # Create a bar chart showing the prediction
        fig, ax = plt.subplots()
        ax.bar([prediction_message], [1], color=color)
        ax.set_title(f'Cervical Cancer Prediction: {prediction_message}')
        ax.set_ylabel('Prediction')
        ax.set_ylim(0, 1.2)  # Make sure the y-axis goes beyond 1

        # Save plot to a BytesIO object
        img = io.BytesIO()
        fig.savefig(img, format='png')
        img.seek(0)
        img_base64 = base64.b64encode(img.getvalue()).decode('utf-8')

        # Prepare suggestions based on prediction
        if prediction_message == "Positive":
            suggestions = """
                <p style="color:red;">It seems there might be a risk of cervical cancer. Please consult with your healthcare provider for further tests and advice. Early detection is key for effective treatment.</p>
                <ul>
                    <li>Consider regular screening (Pap smear, HPV test).</li>
                    <li>Discuss potential treatment options with your doctor.</li>
                    <li>Maintain a healthy lifestyle and diet to support your overall health.</li>
                </ul>
            """
        else:
            suggestions = """
                <p style="color:green;">Good news! The prediction is negative. However, it is important to continue regular check-ups and lead a healthy lifestyle.</p>
                <ul>
                    <li>Regular health check-ups are still recommended.</li>
                    <li>Adopt a healthy diet rich in fruits and vegetables.</li>
                    <li>Exercise regularly and avoid smoking.</li>
                </ul>
            """

        # Pass the prediction, graph, and suggestions to the template
        return render_template('predict.html', prediction=prediction_message, plot_file=img_base64, suggestions=suggestions)

    return render_template('predict.html')



# Helper function to extract user input and convert to dataframe
def get_user_input(request):
    try:
        age = float(request.form['age'])
        num_sexual_partners = int(request.form['num_sexual_partners'])
        first_sexual_intercourse = int(request.form['first_sexual_intercourse'])
        num_pregnancies = int(request.form['num_pregnancies'])
        smokes = int(request.form['smokes'])
        dx_cin = int(request.form['dx_cin'])
        dx_hpv = int(request.form['dx_hpv'])
    except ValueError:
        flash('Please ensure all fields are filled with valid data.', 'danger')
        return redirect(url_for('predict'))
    
    input_data = pd.DataFrame([[age, num_sexual_partners, first_sexual_intercourse, num_pregnancies, smokes, dx_cin, dx_hpv]], 
                              columns=['age', 'num_sexual_partners', 'first_sexual_intercourse', 'num_pregnancies', 'Smokes', 'dx_cin', 'dx_hpv'])
    return input_data

if __name__ == '__main__':
    app.run(debug=True)
