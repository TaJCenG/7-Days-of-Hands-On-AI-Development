from flask import Flask

# Create an instance of the Flask class
app = Flask(__name__)

# Define a route – when someone visits the URL '/', this function runs
@app.route('/')
def home():
    return "<h1>Hello, Flask!</h1><p>This is my first Flask app.</p>"

@app.route('/about')
def about():
    return "<h1>About Page</h1><p>This is a simple Flask demo.</p>"

@app.route('/user/<name>')
def user(name):
    return f"<h1>Hello, {name}!</h1>"

# Run the application
if __name__ == '__main__':
    app.run(debug=True)