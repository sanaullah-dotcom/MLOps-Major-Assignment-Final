from flask import Flask, render_template, request
import joblib
import numpy as np
from PIL import Image

app = Flask(__name__)

model = joblib.load("savedmodel.pth")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']

    image = Image.open(file)

    image = image.convert('L')

    image = image.resize((64,64))

    image = np.array(image).flatten()

    image = image.reshape(1,-1)

    prediction = model.predict(image)

    return f"""
<html>
<head>
<title>Prediction Result</title>
<style>
body {{
    font-family: Arial;
    background:#f4f4f4;
    text-align:center;
    padding-top:100px;
}}

.result {{
    background:white;
    width:400px;
    margin:auto;
    padding:30px;
    border-radius:15px;
    box-shadow:0px 5px 15px rgba(0,0,0,0.2);
}}

h1 {{
    color:#4F46E5;
}}
</style>
</head>

<body>

<div class="result">
    <h1>Prediction Complete</h1>
    <h2>Predicted Class: {prediction[0]}</h2>
</div>

</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)