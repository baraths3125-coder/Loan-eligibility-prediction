import pandas as pd
import pickle
import warnings
import os

warnings.filterwarnings('ignore')

def make_prediction():
    model_path = 'loan_model.pkl'
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found!")
        return

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    print("\n--- Loan Eligibility Prediction ---")
    try:
        # Taking inputs
        gender = input("Gender (Male/Female): ")
        married = input("Married (Yes/No): ")
        dependents = input("Dependents (0/1/2/3+): ")
        education = input("Education (Graduate/Not Graduate): ")
        self_employed = input("Self Employed (Yes/No): ")
        applicant_income = float(input("Applicant Income: "))
        coapplicant_income = float(input("Coapplicant Income: "))
        loan_amount = float(input("Loan Amount: "))
        term = float(input("Loan Amount Term (e.g., 360): "))
        credit_history = float(input("Credit History (1.0 for Good, 0.0 for Bad): "))
        property_area = input("Property Area (Urban/Semiurban/Rural): ")

        # --- FIX: Removed 'Loan_ID' from this dictionary ---
        input_data = pd.DataFrame([{
            'Gender': 1 if gender.lower() == 'male' else 0,
            'Married': 1 if married.lower() == 'yes' else 0,
            'Dependents': int(dependents.replace('+', '')) if dependents else 0,
            'Education': 1 if education.lower() == 'graduate' else 0,
            'Self_Employed': 1 if self_employed.lower() == 'yes' else 0,
            'ApplicantIncome': applicant_income,
            'CoapplicantIncome': coapplicant_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': term,
            'Credit_History': credit_history,
            'Property_Area': 2 if property_area.lower() == 'urban' else (1 if property_area.lower() == 'semiurban' else 0)
        }])

        # Making prediction
        prediction = model.predict(input_data)
        
        print("\n" + "="*35)
        # Check for both numerical and string outputs
        if prediction[0] == 1 or str(prediction[0]).upper() == 'Y':
            print("RESULT: LOAN APPROVED! ✅")
        else:
            print("RESULT: LOAN REJECTED! ❌")
        print("="*35)

    except Exception as e:
        print(f"Error in prediction: {e}")

if __name__ == "__main__":
    make_prediction()