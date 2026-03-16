from django.shortcuts import render, HttpResponse, redirect
from django.contrib.auth.models import User
from django.contrib.auth import authenticate, login as auth_login
import os
from django.conf import settings

from joblib import load
mod = load('./static/Mod.joblib')
try:
    heart_mod = load('./static/Heart_Mod.joblib')
    cancer_mod = load('./static/Cancer_Mod.joblib')
    mental_mod = load('./static/Mental_Mod.joblib')
except Exception as e:
    print("Warning: Could not load some new models.", e)
    heart_mod = None
    cancer_mod = None
    mental_mod = None


# Create your views here.
def index(request):
    # return HttpResponse("this is the home")
    return render(request, "index.html")

def about(request):
    return render(request, "about.html")

def user_login(request):
    error_message = None  # Initialize a variable to hold the error message
    if request.method == "POST":
        username = request.POST.get("username")
        password = request.POST.get("password")
        user = authenticate(request, username=username, password=password)
        if user is not None:
            auth_login(request, user)
            return redirect("diabete")
        else:
            error_message = "Invalid username or password. Please try again."  # Set the error message

    return render(request, "login.html", {'error_message': error_message})  # Pass the message to the template

def registration(request):
    success_message = None  # Initialize a variable to hold the success message
    if request.method == "POST":
        username = request.POST.get("username")
        Email = request.POST.get("email")
        Password = request.POST.get("password")
        Confirm_Password = request.POST.get("confirm_password")
        
        if Password != Confirm_Password:
            return render(request, 'registration.html', {'error_message': "Passwords do not match"})  # Show error on the same page
        
        my_user = User.objects.create_user(username=username, email=Email, password=Password)
        my_user.save()
        success_message = "User created successfully!"  # Set the success message

    return render(request, 'registration.html', {'success_message': success_message})  # Pass the message to the template

def contact(request):
    return render(request, "contact.html")
    
def prediction(request):
    return render(request, "prediction.html")


def diabete(request):
    output = None
    
    if request.method == "POST":
        try:
            # # Get form values
            pregnancies = request.POST.get('pregnancies')
            glucose = request.POST.get('glucose')
            blood_pressure = request.POST.get('bloodPressure')
            skin_thickness = request.POST.get('skinThickness')
            insulin = request.POST.get('insulin')
            bmi = request.POST.get('bmi')
            diabetes_pedigree = request.POST.get('diabetesPedigreeFunction')
            age = request.POST.get('age')

            y_pred = mod.predict([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]])
            if y_pred[0]==0:
                y_pred = 'non-diabetic'
            else:
                y_pred = 'diabetic'
            return render(request, "diabete.html", {'output': y_pred})

        except (ValueError, TypeError) as e:
            error_message = "Please enter valid numeric values for all fields"
            return render(request, "diabete.html", {'error': error_message})
            
        except Exception as e:
            print("Unexpected error:", str(e))
            error_message = f"An error occurred: {str(e)}"
            return render(request, "diabete.html", {'error': error_message})

    return render(request, "diabete.html")

def heart_disease(request):
    output = None
    if request.method == "POST":
        try:
            age = float(request.POST.get('age'))
            sex = float(request.POST.get('sex'))
            cp = float(request.POST.get('cp'))
            trestbps = float(request.POST.get('trestbps'))
            chol = float(request.POST.get('chol'))
            fbs = float(request.POST.get('fbs'))
            restecg = float(request.POST.get('restecg'))
            thalach = float(request.POST.get('thalach'))
            exang = float(request.POST.get('exang'))
            oldpeak = float(request.POST.get('oldpeak'))
            slope = float(request.POST.get('slope'))
            ca = float(request.POST.get('ca'))
            thal = float(request.POST.get('thal'))
            
            y_pred = heart_mod.predict([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
            output = 'High Risk of Heart Disease' if y_pred[0] == 1 else 'Low Risk of Heart Disease'
            return render(request, "heart_disease.html", {'output': output})
        except Exception as e:
            return render(request, "heart_disease.html", {'error': f"Please enter valid values. Error: {str(e)}"})
    return render(request, "heart_disease.html")

def cancer_detection(request):
    output = None
    if request.method == "POST":
        try:
            # top 5 features: mean radius, mean texture, mean perimeter, mean area, mean smoothness
            radius = float(request.POST.get('radius'))
            texture = float(request.POST.get('texture'))
            perimeter = float(request.POST.get('perimeter'))
            area = float(request.POST.get('area'))
            smoothness = float(request.POST.get('smoothness'))
            
            y_pred = cancer_mod.predict([[radius, texture, perimeter, area, smoothness]])
            # 0 is malignant, 1 is benign in sklearn breast cancer dataset typically
            output = 'Benign (Low Risk)' if y_pred[0] == 1 else 'Malignant (High Risk)'
            return render(request, "cancer_detection.html", {'output': output})
        except Exception as e:
            return render(request, "cancer_detection.html", {'error': f"Please enter valid values. Error: {str(e)}"})
    return render(request, "cancer_detection.html")

def mental_health(request):
    output = None
    if request.method == "POST":
        try:
            age = float(request.POST.get('age'))
            sleep_hours = float(request.POST.get('sleep_hours'))
            stress_level = float(request.POST.get('stress_level'))
            physical_activity = float(request.POST.get('physical_activity'))
            social = float(request.POST.get('social'))
            
            y_pred = mental_mod.predict([[age, sleep_hours, stress_level, physical_activity, social]])
            output = 'High Risk of Mental Health Issues' if y_pred[0] == 1 else 'Low Risk (Healthy)'
            return render(request, "mental_health.html", {'output': output})
        except Exception as e:
            return render(request, "mental_health.html", {'error': f"Please enter valid values. Error: {str(e)}"})
    return render(request, "mental_health.html")