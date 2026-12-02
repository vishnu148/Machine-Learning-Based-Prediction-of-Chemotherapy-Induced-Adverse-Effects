from flask import Flask, request, jsonify, send_file
import joblib
from pytorch_tabnet.tab_model import TabNetClassifier
import pandas as pd
import numpy as np
import os
from pdf_gen import generate_patient_report

app = Flask(__name__, static_folder='static', static_url_path='')

@app.route('/')
def serve_index():
    return app.send_static_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = [
            float(data['Global_Health']),
            float(data['Physical_Function']),
            float(data['Emotional_Function']),
            float(data['Social_Function']),
            float(data['Cognitive_Function'])
        ]
        
        feature_names = ['Global_Health', 'Physical_Function', 'Emotional_Function', 'Social_Function', 'Cognitive_Function']
        X_df = pd.DataFrame([features], columns=feature_names)
        
        # Ensure we always dynamically reload the active scaled geometries
        scaler = joblib.load('saved_models/scaler.pkl')
        X_scaled = scaler.transform(X_df)
        
        TARGET_NAMES = ["Fatigue", "Pain", "Insomnia", "Appetite_Loss"]
        models = {}
        for target in TARGET_NAMES:
            model = TabNetClassifier()
            model.load_model(f"saved_models/{target}_model.zip")
            models[target] = model
            
        results = {}
        for target, model in models.items():
            pred = model.predict(X_scaled)[0]
            probs = model.predict_proba(X_scaled)[0]
            
            # Harness the Native Explainability
            explain_matrix, _ = model.explain(X_scaled)
            
            results[target] = {
                "prediction": int(pred),
                "confidence": float(np.max(probs)),
                "explainabilty": explain_matrix[0].tolist()
            }
            
        return jsonify({"status": "success", "results": results})
    
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({"status": "error", "message": str(e)})

@app.route('/download_pdf', methods=['POST'])
def download_pdf():
    data = request.json
    patient_id = data.get('patient_id', 'Anonymous')
    inputs = data['inputs']
    predictions = data['predictions']
    
    pdf_path = generate_patient_report(patient_id, inputs, predictions)
    
    return send_file(pdf_path, as_attachment=True, download_name=f"Patient_{patient_id}_Risk_Report.pdf")

if __name__ == '__main__':
    # Start web-server
    print("\n Web Server securely activated at http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
