"""
Flask Web Application for Schizophrenia Detection
Main application file handling routes, file uploads, and analysis
"""

from flask import Flask, render_template, request, redirect, url_for, send_file, flash, jsonify
from werkzeug.utils import secure_filename
import os
import json
from datetime import datetime
import sys

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.preprocess import EEGPreprocessor
from app.model_inference import SchizophreniaDetector
from app.report_generator import ReportGenerator


# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'dev-secret-key-change-in-production')

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXTENSIONS = {'csv', 'edf', 'bdf'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16 MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize components
preprocessor = EEGPreprocessor()
detector = SchizophreniaDetector()
report_gen = ReportGenerator()

# Store latest analysis results (in production, use a database or session)
latest_results = {}


def allowed_file(filename):
    """Check if uploaded file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Home page with upload form"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """
    Handle file upload and initiate analysis
    """
    try:
        # Check if file was uploaded
        if 'eeg_file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(url_for('index'))
        
        file = request.files['eeg_file']
        
        # Check if file is selected
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(url_for('index'))
        
        # Validate file type
        if not allowed_file(file.filename):
            flash('Invalid file type. Please upload CSV or EDF files only.', 'error')
            return redirect(url_for('index'))
        
        # Get patient information
        patient_name = request.form.get('patient_name', 'Anonymous')
        patient_age = request.form.get('patient_age', 'N/A')
        patient_gender = request.form.get('patient_gender', 'N/A')
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        # Process EEG data
        preprocessed_data = preprocessor.preprocess(filepath)
        
        # Run prediction
        prediction_results = detector.predict(preprocessed_data)
        
        # Store results
        latest_results['patient_info'] = {
            'name': patient_name,
            'age': patient_age,
            'gender': patient_gender,
            'date': datetime.now().strftime('%Y-%m-%d')
        }
        latest_results['analysis'] = prediction_results
        latest_results['preprocessed'] = preprocessed_data
        latest_results['filename'] = unique_filename
        
        # Redirect to results page
        return redirect(url_for('results'))
    
    except Exception as e:
        flash(f'Error processing file: {str(e)}', 'error')
        return redirect(url_for('index'))


@app.route('/results')
def results():
    """
    Display analysis results
    """
    if not latest_results:
        flash('No analysis results available. Please upload an EEG file first.', 'warning')
        return redirect(url_for('index'))
    
    return render_template('results.html', 
                         patient=latest_results.get('patient_info', {}),
                         analysis=latest_results.get('analysis', {}),
                         preprocessed=latest_results.get('preprocessed', {}))


@app.route('/download_report')
def download_report():
    """
    Generate and download PDF report
    """
    try:
        if not latest_results:
            flash('No analysis results available', 'error')
            return redirect(url_for('index'))
        
        # Generate PDF report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        pdf_filename = f"EEG_Analysis_Report_{timestamp}.pdf"
        pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf_filename)
        
        report_gen.generate_report(
            patient_info=latest_results['patient_info'],
            analysis_results=latest_results['analysis'],
            preprocessed_data=latest_results['preprocessed'],
            output_path=pdf_path
        )
        
        # Send file for download
        return send_file(pdf_path, 
                        as_attachment=True,
                        download_name=pdf_filename,
                        mimetype='application/pdf')
    
    except Exception as e:
        flash(f'Error generating report: {str(e)}', 'error')
        return redirect(url_for('results'))


@app.route('/api/chart_data')
def chart_data():
    """
    API endpoint to get chart data for visualizations
    """
    if not latest_results:
        return jsonify({'error': 'No data available'}), 404
    
    preprocessed = latest_results.get('preprocessed', {})
    analysis = latest_results.get('analysis', {})
    
    # Prepare data for charts
    data = {
        'signal': {
            'time': preprocessed.get('plot_time', []).tolist(),
            'amplitude': preprocessed.get('plot_signal', []).tolist()
        },
        'bands': {
            'labels': list(analysis.get('band_powers', {}).keys()),
            'values': list(analysis.get('band_powers', {}).values())
        },
        'spectrum': {
            'frequencies': preprocessed.get('frequencies', [])[:200].tolist(),  # Limit for performance
            'power': preprocessed.get('power_spectrum', [])[:200].tolist()
        }
    }
    
    return jsonify(data)


@app.route('/about')
def about():
    """
    About page with information about the app
    """
    model_info = detector.get_model_info()
    return render_template('about.html', model_info=model_info)


@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    flash('File is too large. Maximum size is 16 MB.', 'error')
    return redirect(url_for('index'))


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return render_template('404.html'), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    return render_template('500.html'), 500


if __name__ == '__main__':
    # Run the application
    # Bind to 0.0.0.0:5000 for Replit compatibility
    app.run(host='0.0.0.0', port=5000, debug=True)
