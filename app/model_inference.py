"""
Machine Learning Model for Schizophrenia Detection
Uses a placeholder CNN model with simulated predictions
In production, this would use a pre-trained model on real EEG data
"""

import numpy as np
import os
import json


class SchizophreniaDetector:
    """
    CNN-based schizophrenia detection model
    Uses feature-based prediction with simulated neural network
    """
    
    def __init__(self):
        """Initialize the model"""
        self.model_loaded = False
        self.feature_weights = None
        self._initialize_model()
    
    def _initialize_model(self):
        """
        Initialize placeholder model
        In production, this would load a pre-trained TensorFlow/PyTorch model
        """
        # Simulated feature weights for each frequency band
        # These weights simulate a trained model's learned parameters
        self.feature_weights = {
            'Delta': 0.15,
            'Theta': 0.25,
            'Alpha': 0.20,
            'Beta': 0.25,
            'Gamma': 0.15
        }
        
        self.model_loaded = True
    
    def _normalize_band_powers(self, band_powers):
        """
        Normalize band powers to 0-1 range
        
        Args:
            band_powers: Dictionary of band powers
            
        Returns:
            Normalized band powers
        """
        values = np.array(list(band_powers.values()))
        
        # Avoid division by zero
        total = np.sum(values)
        if total == 0:
            return {k: 0.0 for k in band_powers.keys()}
        
        normalized = {k: float(v / total) for k, v in band_powers.items()}
        return normalized
    
    def _compute_risk_score(self, band_powers):
        """
        Compute schizophrenia risk score based on EEG band powers
        
        Research suggests schizophrenia patients often show:
        - Increased slow wave activity (Delta, Theta)
        - Decreased Alpha power
        - Altered Beta/Gamma activity
        
        Args:
            band_powers: Dictionary of frequency band powers
            
        Returns:
            Risk score (0-1)
        """
        normalized = self._normalize_band_powers(band_powers)
        
        # Simulate pattern recognition:
        # Higher delta/theta and lower alpha suggests higher risk
        delta_theta = normalized.get('Delta', 0) + normalized.get('Theta', 0)
        alpha = normalized.get('Alpha', 0)
        beta = normalized.get('Beta', 0)
        gamma = normalized.get('Gamma', 0)
        
        # Calculate risk factors
        slow_wave_factor = delta_theta * 1.5  # Increased slow waves
        alpha_factor = (0.4 - alpha) * 1.2  # Decreased alpha
        fast_wave_factor = (beta + gamma) * 0.8  # Beta/Gamma variability
        
        # Combine factors
        risk_score = (slow_wave_factor + alpha_factor + fast_wave_factor) / 3
        
        # Add some controlled randomness to simulate model variability
        noise = np.random.uniform(-0.1, 0.1)
        risk_score = np.clip(risk_score + noise, 0, 1)
        
        return float(risk_score)
    
    def _calculate_confidence(self, risk_score, band_powers):
        """
        Calculate prediction confidence based on signal quality and patterns
        
        Args:
            risk_score: Computed risk score
            band_powers: Dictionary of band powers
            
        Returns:
            Confidence level (0-1)
        """
        # Higher confidence when risk is clearly high or low
        # Lower confidence when risk is intermediate
        
        if risk_score > 0.7 or risk_score < 0.3:
            base_confidence = 0.85
        else:
            base_confidence = 0.70
        
        # Add variability based on signal quality (simulated)
        values = list(band_powers.values())
        signal_quality = 1.0 - (np.std(values) / (np.mean(values) + 1e-6))
        signal_quality = np.clip(signal_quality, 0, 1)
        
        confidence = base_confidence * (0.8 + 0.2 * signal_quality)
        confidence = np.clip(confidence, 0.6, 0.95)
        
        return float(confidence)
    
    def _determine_severity(self, risk_score):
        """
        Determine severity level based on risk score
        
        Args:
            risk_score: Risk score (0-1)
            
        Returns:
            Severity level string
        """
        if risk_score < 0.35:
            return "Low Risk"
        elif risk_score < 0.65:
            return "Moderate Risk"
        else:
            return "High Risk"
    
    def _generate_interpretation(self, risk_score, severity, band_powers):
        """
        Generate clinical interpretation of results
        
        Args:
            risk_score: Computed risk score
            severity: Severity level
            band_powers: Dictionary of band powers
            
        Returns:
            Interpretation text
        """
        normalized = self._normalize_band_powers(band_powers)
        
        interpretations = []
        
        # Analyze slow wave activity
        delta_theta = normalized.get('Delta', 0) + normalized.get('Theta', 0)
        if delta_theta > 0.5:
            interpretations.append("Elevated slow-wave activity (Delta/Theta) detected.")
        
        # Analyze alpha rhythm
        alpha = normalized.get('Alpha', 0)
        if alpha < 0.15:
            interpretations.append("Reduced Alpha rhythm observed.")
        elif alpha > 0.35:
            interpretations.append("Strong Alpha rhythm present.")
        
        # Analyze fast waves
        beta_gamma = normalized.get('Beta', 0) + normalized.get('Gamma', 0)
        if beta_gamma > 0.45:
            interpretations.append("Increased fast-wave activity (Beta/Gamma) detected.")
        
        if not interpretations:
            interpretations.append("EEG patterns within normal variation.")
        
        return " ".join(interpretations)
    
    def predict(self, preprocessed_data):
        """
        Predict schizophrenia likelihood from preprocessed EEG data
        
        Args:
            preprocessed_data: Dictionary from EEGPreprocessor.preprocess()
            
        Returns:
            Dictionary containing:
                - probability: Schizophrenia likelihood (0-100%)
                - risk_score: Raw risk score (0-1)
                - severity: Severity level
                - confidence: Model confidence (0-100%)
                - interpretation: Clinical interpretation
                - band_powers: Normalized band powers
        """
        if not self.model_loaded:
            raise RuntimeError("Model not initialized")
        
        # Extract band powers
        band_powers = preprocessed_data['band_powers']
        
        # Compute risk score
        risk_score = self._compute_risk_score(band_powers)
        
        # Calculate confidence
        confidence = self._calculate_confidence(risk_score, band_powers)
        
        # Determine severity
        severity = self._determine_severity(risk_score)
        
        # Generate interpretation
        interpretation = self._generate_interpretation(risk_score, severity, band_powers)
        
        # Normalize band powers for visualization
        normalized_bands = self._normalize_band_powers(band_powers)
        
        return {
            'probability': round(risk_score * 100, 1),
            'risk_score': round(risk_score, 3),
            'severity': severity,
            'confidence': round(confidence * 100, 1),
            'interpretation': interpretation,
            'band_powers': band_powers,
            'normalized_bands': normalized_bands
        }
    
    def get_model_info(self):
        """
        Get information about the model
        
        Returns:
            Dictionary with model metadata
        """
        return {
            'model_type': 'CNN-based EEG Classifier',
            'version': '1.0.0',
            'framework': 'Simulated Neural Network',
            'status': 'Loaded' if self.model_loaded else 'Not Loaded',
            'features': list(self.feature_weights.keys())
        }
