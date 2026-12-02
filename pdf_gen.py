
from fpdf import FPDF
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
import tempfile
import re

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 16)
        self.set_text_color(41, 128, 185)
        self.cell(
            0, 10,
            'Chemotherapy Side-Effects Predictive Analysis',
            0, 1, 'C'
        )
        self.set_draw_color(41, 128, 185)
        self.line(10, 20, 200, 20)
        self.ln(10)


def generate_patient_report(patient_id, inputs, predictions):
    safe_id = re.sub(r'[^A-Za-z0-9_-]', '_', str(patient_id))
    safe_id = safe_id[:50] or 'Anonymous'

    os.makedirs('results', exist_ok=True)
    pdf_path = os.path.abspath(f'results/Report_{safe_id}.pdf')

    chart_path = None

    try:
        pdf = PDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_font('Arial', 'B', 12)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(0, 10, f'Patient Identifier: {safe_id}', ln=True)
        pdf.ln(5)

        pdf.set_font('Arial', 'B', 11)
        pdf.cell(0, 8, 'Baseline Quality of Life Metrics:', ln=True)
        pdf.set_font('Arial', '', 11)

        for key, value in inputs.items():
            clean_key = str(key).replace('_', ' ')
            pdf.cell(0, 8, f'   - {clean_key}: {value} / 100', ln=True)

        pdf.ln(8)

        pdf.set_font('Arial', 'B', 12)
        pdf.set_text_color(192, 57, 43)
        pdf.cell(0, 10, 'Algorithm Risk Vectors (TabNet Output):', ln=True)

        pdf.set_font('Arial', '', 11)
        pdf.set_text_color(0, 0, 0)

        for key, value in predictions.items():
            label = (
                'Elevated Risk (Side-Effect Detected)'
                if int(value['prediction']) == 1
                else 'Low Risk (No Side-Effect)'
            )
            confidence = round(float(value['confidence']) * 100, 1)
            pdf.multi_cell(
                0, 8,
                f'   {key}: {label} (Confidence: {confidence}%)'
            )

        features = [str(k).replace('_', ' ') for k in inputs.keys()]
        feature_imp = np.zeros(len(features))

        for value in predictions.values():
            importance = np.asarray(
                value['explainabilty'], dtype=float
            ).flatten()

            if len(importance) != len(features):
                raise ValueError(
                    'Explainability values do not match input features.'
                )

            feature_imp += importance

        if predictions:
            feature_imp /= len(predictions)

        with tempfile.NamedTemporaryFile(
            suffix='.png', delete=False
        ) as temp:
            chart_path = temp.name

        plt.figure(figsize=(8, 4), facecolor='white')
        plt.barh(features, feature_imp, color='#3498db')
        plt.xlabel('TabNet Attention / Feature Importance Level')
        plt.title('Core Influential Variables')
        plt.tight_layout()
        plt.savefig(chart_path, dpi=200)
        plt.close()

        pdf.ln(10)
        pdf.set_font('Arial', 'B', 12)
        pdf.set_text_color(41, 128, 185)
        pdf.cell(
            0, 10,
            'Deep Learning Explainability - Feature Attention Weights:',
            ln=True
        )
        pdf.image(chart_path, x=15, w=170)

        pdf.output(pdf_path)

        return pdf_path

    finally:
        plt.close('all')

        if chart_path and os.path.exists(chart_path):
            os.remove(chart_path)
