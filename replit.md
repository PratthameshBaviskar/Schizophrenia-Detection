# EEG Schizophrenia Detection Web Application

## Overview
A comprehensive Flask-based web application for analyzing EEG (electroencephalography) data to assess schizophrenia risk indicators. The system uses advanced signal processing and machine learning to analyze brain wave patterns across different frequency bands.

## Purpose
This application provides:
- EEG file upload and preprocessing (CSV and EDF formats)
- Frequency band analysis (Delta, Theta, Alpha, Beta, Gamma)
- Machine learning-based risk assessment
- Interactive visualizations and dashboards
- Professional PDF report generation

## Project Structure
```
/
├── app/
│   ├── main.py                 # Flask application (routes, uploads, API)
│   ├── preprocess.py           # EEG signal preprocessing and feature extraction
│   ├── model_inference.py      # ML model for schizophrenia prediction
│   ├── report_generator.py     # PDF report generation
│   ├── static/                 # Static assets (CSS, JS)
│   ├── templates/              # HTML templates (Jinja2)
│   │   ├── base.html          # Base template
│   │   ├── index.html         # Upload page
│   │   ├── results.html       # Results dashboard
│   │   ├── about.html         # About page
│   │   ├── 404.html           # Error pages
│   │   └── 500.html
│   ├── models/                 # ML model files (placeholder)
│   └── uploads/                # Temporary file storage
├── sample_eeg_data.csv        # Sample EEG data for testing
├── requirements.txt           # Python dependencies
└── replit.md                  # This file
```

## Technology Stack
- **Backend**: Flask (Python web framework)
- **Signal Processing**: NumPy, SciPy, Pandas
- **EEG Processing**: MNE-Python (for EDF files)
- **Machine Learning**: TensorFlow (simulated model)
- **Visualization**: Matplotlib, Plotly, Chart.js
- **PDF Generation**: ReportLab
- **Frontend**: Bootstrap 5, HTML5, JavaScript

## Features Implemented
1. ✅ File upload interface with drag-and-drop support
2. ✅ EEG signal preprocessing and filtering
3. ✅ Frequency band power extraction (5 bands)
4. ✅ CNN-based risk prediction model (simulated)
5. ✅ Interactive results dashboard with visualizations
6. ✅ Real-time chart generation using Chart.js
7. ✅ PDF report generation with patient info and graphs
8. ✅ Responsive UI design for all devices
9. ✅ Error handling and validation
10. ✅ Sample data for testing

## How to Use

### Running the Application
The Flask server is configured to run automatically via the workflow system:
- Server runs on: http://0.0.0.0:5000
- Access via the webview pane in Replit

### Testing with Sample Data
1. Click "Run" to start the Flask server
2. Navigate to the upload page
3. Enter patient information (name, age, gender)
4. Upload the included `sample_eeg_data.csv` file
5. View the analysis results on the dashboard
6. Download the PDF report

### Uploading Custom EEG Files
Supported formats:
- **CSV**: Time-series data with columns for channels
- **EDF/BDF**: Standard medical EEG formats

## Key Components

### 1. Preprocessing (app/preprocess.py)
- Loads CSV and EDF files
- Applies bandpass filtering for each frequency band
- Computes power spectrum using FFT
- Extracts band power features

### 2. Model Inference (app/model_inference.py)
- Simulated CNN-based classifier
- Analyzes frequency band patterns
- Computes risk score (0-100%)
- Determines severity level (Low/Moderate/High)
- Generates clinical interpretation

### 3. Report Generation (app/report_generator.py)
- Creates professional PDF reports
- Includes patient information
- Embeds signal waveforms and charts
- Provides clinical recommendations
- Includes important disclaimers

### 4. Flask Application (app/main.py)
- Handles file uploads securely
- Manages routing and sessions
- Provides API endpoints for chart data
- Generates and serves PDF reports

## API Endpoints
- `GET /` - Upload page
- `POST /upload` - Handle file upload and analysis
- `GET /results` - Display analysis results
- `GET /download_report` - Download PDF report
- `GET /api/chart_data` - JSON data for visualizations
- `GET /about` - Information about the app

## Important Notes

### Disclaimer
⚠️ This application is for **research and educational purposes only**. It should NOT be used for clinical diagnosis. Schizophrenia diagnosis requires comprehensive evaluation by qualified healthcare professionals.

### Model Information
The current implementation uses a **simulated prediction model** based on known EEG patterns in schizophrenia research. In production, this would be replaced with a pre-trained model on real clinical data.

### Research Background
Studies show that schizophrenia patients often exhibit:
- Increased slow-wave activity (Delta/Theta bands)
- Reduced Alpha rhythm
- Altered Beta/Gamma oscillations

## Dependencies
All required packages are listed in `requirements.txt`:
- Flask==3.0.0
- numpy==1.24.3
- pandas==2.0.3
- scipy==1.11.3
- matplotlib==3.7.3
- plotly==5.17.0
- tensorflow==2.15.0
- mne==1.5.1
- reportlab==4.0.7
- Pillow==10.1.0
- Werkzeug==3.0.1

## Recent Changes
- 2025-10-27: Frontend Redesign - COGNISCAN PRO Theme
  - Completely redesigned UI to match COGNISCAN PRO professional medical interface
  - Implemented dark theme with navy blue background and cyan accents
  - Created animated SVG brain graphic with glowing effect
  - Built dashboard-style home page with information cards
  - Added bottom navigation bar (Home, Reports, Insights, Settings)
  - Updated all pages (index, results, about) with consistent dark theme
  - Preserved all existing functionality (upload, analysis, PDF generation)
  - Maintained responsive design for all devices

- 2025-10-27: Initial application build
  - Created complete Flask application structure
  - Implemented EEG preprocessing pipeline
  - Built ML inference system with simulated model
  - Developed PDF report generation
  - Designed responsive UI with Bootstrap
  - Added sample EEG data for testing
  - Configured Flask workflow for Replit

## Future Enhancements
- [ ] Integrate real pre-trained EEG classification models
- [ ] Add multi-channel EEG analysis with topographic maps
- [ ] Implement patient history tracking
- [ ] Add batch processing for multiple files
- [ ] Create advanced visualization options
- [ ] Add user authentication and data persistence
- [ ] Implement real-time EEG streaming analysis

## Development Guidelines
- Always bind server to 0.0.0.0:5000 for Replit compatibility
- Use secure file upload practices (Werkzeug)
- Validate all user inputs
- Handle errors gracefully with user-friendly messages
- Keep medical disclaimers visible

## User Preferences
None specified yet.

## Contact
For issues or questions about this application, refer to the code documentation in each module.
