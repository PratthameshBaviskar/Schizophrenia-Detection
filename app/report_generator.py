"""
PDF Report Generator for Schizophrenia Detection Results
Creates professional medical-grade reports with charts and analysis
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import io
from datetime import datetime
import os


class ReportGenerator:
    """
    Generates comprehensive PDF reports for EEG analysis results
    """
    
    def __init__(self):
        """Initialize report generator"""
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles for the report"""
        
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.black,
            spaceAfter=30,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        ))
        
        # Section heading
        self.styles.add(ParagraphStyle(
            name='SectionHead',
            parent=self.styles['Heading2'],
            fontSize=14,
            textColor=colors.black,
            spaceAfter=12,
            spaceBefore=12,
            fontName='Helvetica-Bold'
        ))
        
        # Body text
        self.styles.add(ParagraphStyle(
            name='CustomBodyText',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=12,
            alignment=TA_LEFT
        ))
    
    def _create_signal_plot(self, time_data, signal_data):
        """
        Create EEG signal waveform plot
        
        Args:
            time_data: Time axis values
            signal_data: Signal amplitude values
            
        Returns:
            BytesIO object containing PNG image
        """
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(time_data, signal_data, color='black', linewidth=0.5)
        ax.set_xlabel('Time (seconds)', fontsize=10)
        ax.set_ylabel('Amplitude (μV)', fontsize=10)
        ax.set_title('EEG Signal Waveform', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Save to bytes
        img_buffer = io.BytesIO()
        plt.tight_layout()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        img_buffer.seek(0)
        
        return img_buffer
    
    def _create_band_power_plot(self, band_powers):
        """
        Create frequency band power bar chart
        
        Args:
            band_powers: Dictionary of band powers
            
        Returns:
            BytesIO object containing PNG image
        """
        bands = list(band_powers.keys())
        powers = list(band_powers.values())
        
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(bands, powers, color='gray', edgecolor='black', linewidth=1.5)
        
        ax.set_xlabel('Frequency Band', fontsize=11, fontweight='bold')
        ax.set_ylabel('Power (μV²)', fontsize=11, fontweight='bold')
        ax.set_title('EEG Frequency Band Power Distribution', fontsize=12, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2e}',
                   ha='center', va='bottom', fontsize=9)
        
        # Save to bytes
        img_buffer = io.BytesIO()
        plt.tight_layout()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        img_buffer.seek(0)
        
        return img_buffer
    
    def _create_spectrum_plot(self, frequencies, power_spectrum):
        """
        Create power spectrum plot
        
        Args:
            frequencies: Frequency values
            power_spectrum: Power values
            
        Returns:
            BytesIO object containing PNG image
        """
        # Limit to 0-50 Hz for clarity
        mask = frequencies <= 50
        freqs = frequencies[mask]
        power = power_spectrum[mask]
        
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(freqs, power, color='black', linewidth=1)
        ax.fill_between(freqs, power, alpha=0.3, color='gray')
        
        ax.set_xlabel('Frequency (Hz)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Power', fontsize=11, fontweight='bold')
        ax.set_title('EEG Power Spectrum', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 50)
        
        # Save to bytes
        img_buffer = io.BytesIO()
        plt.tight_layout()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        img_buffer.seek(0)
        
        return img_buffer
    
    def _get_recommendations(self, severity, probability):
        """
        Generate clinical recommendations based on results
        
        Args:
            severity: Risk severity level
            probability: Risk probability percentage
            
        Returns:
            List of recommendation strings
        """
        recommendations = []
        
        if severity == "High Risk":
            recommendations.append("• Recommend comprehensive psychiatric evaluation by a qualified professional")
            recommendations.append("• Consider additional diagnostic assessments including clinical interview")
            recommendations.append("• Monitor for behavioral changes and cognitive symptoms")
            recommendations.append("• Family history assessment recommended")
        elif severity == "Moderate Risk":
            recommendations.append("• Follow-up EEG recording recommended within 3-6 months")
            recommendations.append("• Clinical screening for psychotic symptoms advised")
            recommendations.append("• Consider lifestyle and stress management interventions")
            recommendations.append("• Regular monitoring recommended")
        else:
            recommendations.append("• Results suggest low risk based on EEG analysis")
            recommendations.append("• Continue routine health monitoring")
            recommendations.append("• Maintain healthy lifestyle practices")
            recommendations.append("• Repeat assessment if symptoms develop")
        
        recommendations.append("• This analysis is for research purposes only and should not replace professional diagnosis")
        
        return recommendations
    
    def generate_report(self, patient_info, analysis_results, preprocessed_data, output_path):
        """
        Generate comprehensive PDF report
        
        Args:
            patient_info: Dictionary with patient details (name, age, gender, date)
            analysis_results: Dictionary from model prediction
            preprocessed_data: Dictionary from preprocessing
            output_path: Path to save PDF file
            
        Returns:
            Path to generated PDF file
        """
        # Create PDF document
        doc = SimpleDocTemplate(output_path, pagesize=letter,
                               topMargin=0.75*inch, bottomMargin=0.75*inch,
                               leftMargin=0.75*inch, rightMargin=0.75*inch)
        
        story = []
        
        # Title
        title = Paragraph("EEG Analysis Report<br/>Schizophrenia Risk Assessment", 
                         self.styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 0.3*inch))
        
        # Patient Information Table
        story.append(Paragraph("Patient Information", self.styles['SectionHead']))
        
        patient_data = [
            ['Patient Name:', patient_info.get('name', 'N/A')],
            ['Age:', str(patient_info.get('age', 'N/A'))],
            ['Gender:', patient_info.get('gender', 'N/A')],
            ['Analysis Date:', patient_info.get('date', datetime.now().strftime('%Y-%m-%d'))],
            ['Recording Duration:', f"{preprocessed_data['duration']:.1f} seconds"],
            ['Channels:', str(preprocessed_data['n_channels'])]
        ]
        
        patient_table = Table(patient_data, colWidths=[2*inch, 4*inch])
        patient_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
        ]))
        
        story.append(patient_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Analysis Results
        story.append(Paragraph("Analysis Results", self.styles['SectionHead']))
        
        # Results table
        results_data = [
            ['Risk Probability:', f"{analysis_results['probability']}%"],
            ['Risk Level:', analysis_results['severity']],
            ['Model Confidence:', f"{analysis_results['confidence']}%"],
            ['Interpretation:', analysis_results['interpretation']]
        ]
        
        results_table = Table(results_data, colWidths=[2*inch, 4*inch])
        results_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        
        story.append(results_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Signal Visualization
        story.append(Paragraph("EEG Signal Analysis", self.styles['SectionHead']))
        
        # Create and add signal plot
        signal_img = self._create_signal_plot(
            preprocessed_data['plot_time'],
            preprocessed_data['plot_signal']
        )
        story.append(Image(signal_img, width=6*inch, height=2.25*inch))
        story.append(Spacer(1, 0.2*inch))
        
        # Create and add band power plot
        band_img = self._create_band_power_plot(analysis_results['band_powers'])
        story.append(Image(band_img, width=6*inch, height=3*inch))
        story.append(Spacer(1, 0.2*inch))
        
        # Create and add spectrum plot
        spectrum_img = self._create_spectrum_plot(
            preprocessed_data['frequencies'],
            preprocessed_data['power_spectrum']
        )
        story.append(Image(spectrum_img, width=6*inch, height=2.6*inch))
        
        # Page break before recommendations
        story.append(PageBreak())
        
        # Recommendations
        story.append(Paragraph("Clinical Recommendations", self.styles['SectionHead']))
        
        recommendations = self._get_recommendations(
            analysis_results['severity'],
            analysis_results['probability']
        )
        
        for rec in recommendations:
            story.append(Paragraph(rec, self.styles['CustomBodyText']))
        
        story.append(Spacer(1, 0.3*inch))
        
        # Disclaimer
        story.append(Paragraph("Important Disclaimer", self.styles['SectionHead']))
        disclaimer_text = """
        This automated EEG analysis is intended for research and educational purposes only. 
        It should not be used as a sole diagnostic tool. The results presented here are based 
        on computational analysis of EEG signals and should be interpreted by qualified healthcare 
        professionals in conjunction with clinical assessment, patient history, and other diagnostic 
        criteria. Schizophrenia diagnosis requires comprehensive evaluation by trained psychiatrists 
        and cannot be determined by EEG analysis alone.
        """
        story.append(Paragraph(disclaimer_text, self.styles['CustomBodyText']))
        
        # Footer
        story.append(Spacer(1, 0.3*inch))
        footer_text = f"Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        footer = Paragraph(footer_text, ParagraphStyle(
            name='Footer',
            parent=self.styles['Normal'],
            fontSize=9,
            textColor=colors.grey,
            alignment=TA_CENTER
        ))
        story.append(footer)
        
        # Build PDF
        doc.build(story)
        
        return output_path
