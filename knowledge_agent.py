"""
Knowledge-Based Expert System for Diabetes Risk Assessment
This module uses medical rules and health indicators to provide an independent
diabetes risk assessment that combines with the ML model prediction.
"""

class DiabetesKnowledgeAgent:
    """
    Rule-based expert system for diabetes risk assessment.
    Evaluates health indicators based on medical knowledge and guidelines.
    """
    
    def __init__(self):
        """Initialize the knowledge agent with medical rules and thresholds."""
        self.risk_score = 0
        self.rules_applied = []
        
    def evaluate(self, health_data):
        """
        Evaluate health data using medical rules and return risk assessment.
        
        Args:
            health_data: Dictionary containing health indicators
            
        Returns:
            dict: Risk assessment with score, level, and reasoning
        """
        self.risk_score = 0
        self.rules_applied = []
        
        # Rule 1: BMI Assessment (Primary Risk Factor)
        self._evaluate_bmi(health_data['BMI'])
        
        # Rule 2: Blood Pressure Assessment
        self._evaluate_blood_pressure(health_data['HighBp'])
        
        # Rule 3: Cholesterol Assessment
        self._evaluate_cholesterol(health_data['HighChol'], health_data['CholCheck'])
        
        # Rule 4: Lifestyle Factors
        self._evaluate_lifestyle(health_data)
        
        # Rule 5: Age Factor
        self._evaluate_age(health_data['Age'])
        
        # Rule 6: Health Conditions
        self._evaluate_health_conditions(health_data)
        
        # Rule 7: General Health & Mental Health
        self._evaluate_general_health(health_data['GenHlth'], health_data['MentHlth'])
        
        # Normalize score to 0-2 range (matching ML model output)
        normalized_score = self._normalize_score()
        
        return {
            'agent_score': normalized_score,
            'agent_risk_level': self._get_risk_level(normalized_score),
            'confidence': self._calculate_confidence(),
            'reasoning': self.rules_applied
        }
    
    def _evaluate_bmi(self, bmi):
        """Evaluate BMI - one of the strongest predictors of diabetes."""
        weight = 0
        
        if bmi < 18.5:
            self.risk_score += 0  # Underweight - no additional risk
            reasoning = "BMI < 18.5 (Underweight): No diabetes risk from BMI"
        elif 18.5 <= bmi < 25:
            self.risk_score += 0  # Normal weight
            reasoning = "BMI 18.5-25 (Normal): Healthy weight range"
        elif 25 <= bmi < 30:
            self.risk_score += 1  # Overweight
            reasoning = "BMI 25-30 (Overweight): Increased diabetes risk"
        elif 30 <= bmi < 35:
            self.risk_score += 1.5  # Obese Class I
            reasoning = "BMI 30-35 (Obese Class I): Significant diabetes risk"
        else:
            self.risk_score += 2  # Obese Class II/III
            reasoning = "BMI > 35 (Severely Obese): Very high diabetes risk"
        
        self.rules_applied.append(reasoning)
    
    def _evaluate_blood_pressure(self, high_bp):
        """Evaluate high blood pressure - major diabetes risk factor."""
        if high_bp == 1:
            self.risk_score += 0.8
            self.rules_applied.append("High Blood Pressure: Increases diabetes risk by 40%")
        else:
            self.rules_applied.append("Normal Blood Pressure: No additional risk")
    
    def _evaluate_cholesterol(self, high_chol, chol_check):
        """Evaluate cholesterol levels and monitoring."""
        if high_chol == 1:
            self.risk_score += 0.6
            self.rules_applied.append("High Cholesterol: Increases diabetes risk")
        
        if chol_check == 0:
            self.risk_score += 0.3
            self.rules_applied.append("Cholesterol Not Checked: Missing important health indicator")
    
    def _evaluate_lifestyle(self, data):
        """Evaluate lifestyle factors - smoking, physical activity, diet."""
        lifestyle_score = 0
        reasons = []
        
        # Smoking
        if data['Smoker'] == 1:
            lifestyle_score += 0.5
            reasons.append("Smoker: Increases diabetes complications risk")
        else:
            reasons.append("Non-smoker: Reduces disease risk")
        
        # Physical Activity
        if data['PhysActivity'] == 0:
            lifestyle_score += 0.7
            reasons.append("No Physical Activity: Significantly increases risk")
        else:
            reasons.append("Regular Physical Activity: Protective factor")
        
        # Fruit Consumption
        if data['Fruits'] == 0:
            lifestyle_score += 0.3
            reasons.append("No Fruit Consumption: Dietary risk factor")
        else:
            reasons.append("Fruit Consumption: Healthy dietary habit")
        
        # Vegetable Consumption
        if data['Veggies'] == 0:
            lifestyle_score += 0.3
            reasons.append("No Vegetable Consumption: Dietary risk factor")
        else:
            reasons.append("Vegetable Consumption: Healthy dietary habit")
        
        # Heavy Alcohol Consumption
        if data['HvyAlcoholConsump'] == 1:
            lifestyle_score += 0.4
            reasons.append("Heavy Alcohol Consumption: Increases diabetes risk")
        else:
            reasons.append("Moderate Alcohol: Lower risk")
        
        self.risk_score += lifestyle_score
        self.rules_applied.extend(reasons)
    
    def _evaluate_age(self, age):
        """Evaluate age - diabetes risk increases with age."""
        # Age scale: 1=18-24, 13=80+
        age_risk = 0
        
        if age <= 3:  # Age < 35
            age_risk = 0
            reasoning = "Age < 35: Low age-related risk"
        elif age <= 6:  # Age 35-54
            age_risk = 0.5
            reasoning = "Age 35-54: Moderate age-related risk"
        elif age <= 10:  # Age 55-74
            age_risk = 1.0
            reasoning = "Age 55-74: High age-related risk"
        else:  # Age 75+
            age_risk = 1.5
            reasoning = "Age 75+: Very high age-related risk"
        
        self.risk_score += age_risk
        self.rules_applied.append(reasoning)
    
    def _evaluate_health_conditions(self, data):
        """Evaluate other health conditions that correlate with diabetes."""
        condition_score = 0
        
        if data['Stroke'] == 1:
            condition_score += 0.7
            self.rules_applied.append("History of Stroke: Strong diabetes risk indicator")
        
        if data['HeartDiseaseorAttack'] == 1:
            condition_score += 0.7
            self.rules_applied.append("History of Heart Disease: Strong diabetes risk indicator")
        
        if data['DiffWalk'] == 1:
            condition_score += 0.5
            self.rules_applied.append("Difficulty Walking: Indicates mobility/metabolic issues")
        
        if data['AnyHealthcare'] == 0:
            condition_score += 0.4
            self.rules_applied.append("No Healthcare Access: Limits disease management")
        
        if data['NoDocbcCost'] == 1:
            condition_score += 0.3
            self.rules_applied.append("Doctor Visit Delayed Due to Cost: Healthcare access issues")
        
        self.risk_score += condition_score
    
    def _evaluate_general_health(self, gen_health, ment_health):
        """Evaluate self-reported general and mental health."""
        # GenHlth: 1=Excellent to 5=Poor
        if gen_health >= 4:  # Poor/Fair health
            self.risk_score += 0.7
            self.rules_applied.append("Poor/Fair General Health: Strong diabetes risk indicator")
        elif gen_health == 3:
            self.risk_score += 0.4
            self.rules_applied.append("Average General Health: Moderate diabetes risk")
        else:
            self.rules_applied.append("Good/Excellent General Health: Lower risk profile")
        
        # Mental Health
        if ment_health > 15:  # Poor mental health (>15 days bad)
            self.risk_score += 0.3
            self.rules_applied.append("Poor Mental Health: May increase diabetes complications")
    
    def _normalize_score(self):
        """Normalize the risk score to 0-2 range matching ML model output."""
        # Map continuous score to 0, 1, or 2
        if self.risk_score <= 2:
            return 0  # Low risk
        elif self.risk_score <= 4:
            return 1  # Medium risk
        else:
            return 2  # High risk
    
    def _get_risk_level(self, score):
        """Convert numeric score to risk level text."""
        if score == 0:
            return "Low Risk"
        elif score == 1:
            return "Medium Risk"
        else:
            return "High Risk"
    
    def _calculate_confidence(self):
        """Calculate confidence level of the assessment (0-1)."""
        # More rules applied = higher confidence
        base_confidence = min(len(self.rules_applied) / 15, 1.0)
        return round(base_confidence, 2)


def combine_predictions(ml_prediction, agent_assessment):
    """
    Combine ML model prediction with knowledge agent assessment.
    
    Args:
        ml_prediction: Numeric prediction from ML model (0, 1, or 2)
        agent_assessment: Assessment dict from knowledge agent
        
    Returns:
        dict: Combined final prediction with reasoning
    """
    agent_score = agent_assessment['agent_score']
    
    # Average the two predictions
    combined_score = (ml_prediction + agent_score) / 2
    
    # Round to nearest integer for final classification
    final_prediction = round(combined_score)
    
    # Ensure within 0-2 range
    final_prediction = min(max(final_prediction, 0), 2)
    
    # Determine confidence based on agreement
    agreement = 1 - (abs(ml_prediction - agent_score) / 2)
    final_confidence = round((agent_assessment['confidence'] * agreement), 2)
    
    # Risk level mapping
    risk_levels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
    
    return {
        'final_prediction': final_prediction,
        'risk_level': risk_levels[final_prediction],
        'ml_model_score': ml_prediction,
        'agent_score': agent_score,
        'agreement_level': round(agreement, 2),
        'combined_confidence': final_confidence,
        'agent_reasoning': agent_assessment['reasoning']
    }
