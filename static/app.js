let currentInputs = {};
let currentPredictions = {};

document.getElementById('predictForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const elements = ['Global_Health', 'Physical_Function', 'Emotional_Function', 'Social_Function', 'Cognitive_Function'];
    
    currentInputs = {};
    elements.forEach(el => {
        currentInputs[el] = document.getElementById(el).value;
    });

    const loader = document.getElementById('loader');
    const resultsPanel = document.getElementById('resultsPanel');
    const resultsGrid = document.getElementById('resultsGrid');
    const exportZone = document.getElementById('exportZone');
    
    loader.classList.remove('hidden');
    resultsPanel.classList.add('hidden');
    
    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(currentInputs)
        });
        
        const data = await res.json();
        
        if(data.status === 'success') {
            currentPredictions = data.results;
            
            resultsGrid.innerHTML = '';
            
            for (const [target, info] of Object.entries(currentPredictions)) {
                const isRisk = info.prediction === 1;
                const conf = (info.confidence * 100).toFixed(1);
                
                const html = `
                    <div class="result-card ${isRisk ? 'danger' : 'success'}">
                        <div>
                            <div class="target-name">${target.replace('_', ' ')}</div>
                            <div class="target-pred">Confidence: ${conf}%</div>
                        </div>
                        <div class="badge ${isRisk ? 'badge-danger' : 'badge-success'}">
                            ${isRisk ? 'Risk Present' : 'No Risk'}
                        </div>
                    </div>
                `;
                resultsGrid.innerHTML += html;
            }
            
            loader.classList.add('hidden');
            resultsPanel.classList.remove('hidden');
            exportZone.classList.remove('hidden');
            
        } else {
            alert('Error in prediction: ' + data.message);
            loader.classList.add('hidden');
        }
        
    } catch(err) {
        alert('Server communication failed.');
        loader.classList.add('hidden');
    }
});

document.getElementById('downloadPdfBtn').addEventListener('click', async () => {
    const patient_id = document.getElementById('patient_id').value || 'Anonymous';
    
    try {
        const res = await fetch('/download_pdf', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                patient_id: patient_id,
                inputs: currentInputs,
                predictions: currentPredictions
            })
        });
        
        if (res.ok) {
            const blob = await res.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.style.display = 'none';
            a.href = url;
            a.download = `Patient_${patient_id}_Report.pdf`;
            document.body.appendChild(a);
            a.click();
            window.URL.revokeObjectURL(url);
            alert('PDF Document Generated Successfully with Model Explainability!');
        } else {
            alert('PDF Generation failed on the server.');
        }
        
    } catch(err) {
        alert('Network error downloading PDF');
    }
});
