from flask import Flask, render_template, request
import joblib
import numpy as np

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("Cust_satisfaction_model_joblib")

app = Flask(__name__)

# ==========================
# SAFE FUNCTION
# ==========================
def get_int(value, default=0):
    try:
        return int(value)
    except:
        return default


# ==========================
# ENCODING DICTIONARIES
# ==========================

gender_dict = {
    "male":1,
    "female":2
}

customer_type_dict = {
    "loyal":1,
    "disloyal":2
}

travel_type_dict = {
    "business":1,
    "personal":2
}

class_dict = {
    "eco":1,
    "eco_plus":2,
    "business":3
}

satisfaction_map = {
    0:"😞 Unsatisfied",
    1:"😊 Satisfied"
}

# ==========================
# ROUTES
# ==========================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/project")
def project():
    return render_template("project.html")


# ==========================
# PREDICTION
# ==========================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        gender = gender_dict.get(request.form.get("gender"),0)
        customer_type = customer_type_dict.get(request.form.get("customer_type"),0)
        travel_type = travel_type_dict.get(request.form.get("type_of_travel"),0)
        class_type = class_dict.get(request.form.get("class"),0)

        satisfaction = get_int(request.form.get("satisfaction"))

        age = get_int(request.form.get("age"))
        flight_distance = get_int(request.form.get("flight_distance"))

        inflight_ent = get_int(request.form.get("inflight_entertainment"))
        baggage = get_int(request.form.get("baggage_handling"))
        cleanliness = get_int(request.form.get("cleanliness"))

        departure_delay = get_int(request.form.get("departure_delay"))
        arrival_delay = get_int(request.form.get("arrival_delay"))


        # ==========================
        # FEATURE VECTOR (12 FEATURES)
        # ==========================

        features = np.array([[

            gender,
            customer_type,
            travel_type,
            class_type,
            satisfaction,
            age,
            flight_distance,
            inflight_ent,
            baggage,
            cleanliness,
            departure_delay,
            arrival_delay

        ]])


        prediction = model.predict(features)[0]

        result = satisfaction_map.get(int(prediction), prediction)

        return render_template("project.html", prediction=result)

    except Exception as e:

        return render_template("project.html", prediction=f"Error : {str(e)}")


# ==========================
# RUN APP
# ==========================

if __name__ == "__main__":
    app.run(debug=True)