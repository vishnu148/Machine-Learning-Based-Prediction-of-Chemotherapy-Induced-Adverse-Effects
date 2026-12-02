from fpdf import FPDF
import matplotlib
matplotlib.use('Agg') # Safe headless mode
import matplotlib.pyplot as plt
import numpy as np
import os

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 16)
        self.set_text_color(41, 128, 185)
        self.cell(0, 10, 'Chemotherapy Side-Effects Predictive Analysis', 0, 1, 'C')
        self.set_draw_color(41, 128, 185)
        self.line(10, 20, 200, 20)
        self.ln(10)

def generate_patient_report(patient_id, inputs, predictions):
    pdf = PDF()
    pdf.add_page()
    
    # 1. Patient Profile
    pdf.set_font("Arial", 'B', 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 10, f"Patient Identifier: {patient_id}", ln=True)
    pdf.ln(5)
    
    # Input summary
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(0, 8, "Baseline Quality of Life Metrics:", ln=True)
    pdf.set_font("Arial", '', 11)
    
    for k, v in inputs.items():
        clean_key = k.replace('_', ' ')
        pdf.cell(0, 8, f"   - {clean_key}: {v} / 100", ln=True)
    
    pdf.ln(8)
    
    # Predictions
    pdf.set_font("Arial", 'B', 12)
    pdf.set_text_color(192, 57, 43)
    pdf.cell(0, 10, "Algorithm Risk Vectors (TabNet Output):", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.set_text_color(0, 0, 0)
    
    for k, v in predictions.items():
        pred_label = "Elevated Risk (Side-Effect Detected)" if v['prediction'] == 1 else "Low Risk (No Side-Effect)"
        conf = round(v['confidence'] * 100, 1)
        pdf.cell(0, 8, f"   {k}: {pred_label} (Confidence: {conf}%)", ln=True)
        
    # Generate Robust Explainability Graph
    features = [k.replace('_', ' ') for k in inputs.keys()]
    feature_imp = np.zeros(len(features))
    for k, v in predictions.items():
        feature_imp += np.array(v['explainabilty'])
    feature_imp = feature_imp / len(predictions)
    
    plt.figure(figsize=(8, 4), facecolor='white')
    plt.barh(features, feature_imp, color='#3498db')
    plt.xlabel('TabNet Attention / Feature Importance Level')
    plt.title(f'Core Influential Variables for Patient {patient_id}')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('temp_explain.png', dpi=300)
    plt.close()
    
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 12)
    pdf.set_text_color(41, 128, 185)
    pdf.cell(0, 10, "Deep Learning Explainability - Feature Attention Weights:", ln=True)
    pdf.image('temp_explain.png', x=15, w=170)
    
    # Cleanup graphic
    if os.path.exists('temp_explain.png'):
        os.remove('temp_explain.png')
    
    os.makedirs('results', exist_ok=True)
    pdf_path = f"results/Report_{patient_id}.pdf"
    pdf.output(pdf_path)
    
    return pdf_path
