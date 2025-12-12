import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple, Any

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    XGBClassifier = None

from sample_data import (
    BUSINESS_BENCHMARKS, 
    LAND_RATES_BY_REGION,
    calculate_expected_metrics,
    generate_sample_dataset,
    FRAUD_TYPES,
    MAJOR_INDIAN_FRAUD_CASES,
    get_similar_fraud_cases,
    SMALL_VENDOR_TYPES,
    SMALL_VENDOR_FRAUD_PATTERNS,
    ENHANCED_VENDOR_INDICATORS,
    AGE_RISK_SCORING,
    LOAN_STATUS_TYPES,
    LOCATION_DENSITY_TYPES,
    MIGRATION_DISTANCE_BRACKETS,
    INCOME_PATTERN_TYPES
)


class FraudDetectionEngine:
    def __init__(self):
        self.sample_data = generate_sample_dataset(500)
        self.scaler = StandardScaler()
        self.isolation_forest = None
        self.random_forest = None
        self.xgboost_model = None
        self._train_models()
    
    def _train_models(self):
        features = self._extract_features(self.sample_data)
        labels = self.sample_data['is_fraudulent'].astype(int).values
        
        self.scaler.fit(features)
        scaled_features = self.scaler.transform(features)
        
        self.isolation_forest = IsolationForest(
            contamination=0.15,
            random_state=42,
            n_estimators=100
        )
        self.isolation_forest.fit(scaled_features)
        
        X_train, X_test, y_train, y_test = train_test_split(
            scaled_features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        self.random_forest = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'
        )
        self.random_forest.fit(X_train, y_train)
        
        if XGBOOST_AVAILABLE and XGBClassifier is not None:
            self.xgboost_model = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                scale_pos_weight=len(y_train[y_train==0]) / max(len(y_train[y_train==1]), 1),
                eval_metric='logloss'
            )
            self.xgboost_model.fit(X_train, y_train)
        else:
            self.xgboost_model = None
    
    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        features = []
        
        for _, row in df.iterrows():
            benchmarks = BUSINESS_BENCHMARKS.get(
                row["business_type"], 
                BUSINESS_BENCHMARKS["Small Shop"]
            )
            
            expected_elec_mid = row["total_land_sqft"] * np.mean(benchmarks["electricity_kwh_per_sqft"])
            elec_ratio = row["electricity_consumption_kwh"] / max(expected_elec_mid, 1)
            
            expected_rev_mid = row["total_land_sqft"] * np.mean(benchmarks["revenue_per_sqft"])
            rev_ratio = row["declared_revenue"] / max(expected_rev_mid, 1)
            
            expected_emp_mid = row["num_outlets"] * np.mean(benchmarks["employees_per_outlet"])
            emp_ratio = row["num_employees"] / max(expected_emp_mid, 1)
            
            tax_rate = row["declared_tax_paid"] / max(row["declared_revenue"], 1)
            expected_tax_mid = np.mean(benchmarks["expected_tax_rate"])
            tax_ratio = tax_rate / max(expected_tax_mid, 0.01)
            
            land_rate_range = LAND_RATES_BY_REGION.get(row["region"], (1000, 10000))
            land_rate_normalized = (row["land_rate_per_sqft"] - land_rate_range[0]) / max(land_rate_range[1] - land_rate_range[0], 1)
            
            tycoon_score = {
                "None": 0,
                "Distant/Indirect": 0.25,
                "Business Associate": 0.5,
                "Close Business Partner": 0.75,
                "Family/Direct Relationship": 1.0
            }.get(row["tycoon_connection_level"], 0)
            
            revenue_per_employee = row["declared_revenue"] / max(row["num_employees"], 1)
            revenue_per_outlet = row["declared_revenue"] / max(row["num_outlets"], 1)
            land_per_outlet = row["total_land_sqft"] / max(row["num_outlets"], 1)
            
            features.append([
                elec_ratio,
                rev_ratio,
                emp_ratio,
                tax_ratio,
                land_rate_normalized,
                tycoon_score,
                revenue_per_employee / 100000,
                revenue_per_outlet / 1000000,
                land_per_outlet / 10000,
                1 if row["is_stock_listed"] else 0,
                row["years_in_operation"] / 30
            ])
        
        return np.array(features)
    
    def calculate_age_risk_score(self, age: int) -> Tuple[float, str]:
        for bracket_name, bracket_data in AGE_RISK_SCORING.items():
            if bracket_data["min"] <= age <= bracket_data["max"]:
                return bracket_data["risk_score"], bracket_data["description"]
        return 50, "Unknown age bracket"
    
    def calculate_income_volatility(self, monthly_incomes: List[float]) -> Tuple[float, str]:
        if not monthly_incomes or len(monthly_incomes) < 2:
            return 0, "Insufficient data for volatility calculation"
        
        mean_income = np.mean(monthly_incomes)
        if mean_income == 0:
            return 100, "Zero mean income - highly suspicious"
        
        std_dev = np.std(monthly_incomes)
        volatility = (std_dev / mean_income) * 100
        
        if volatility > 50:
            return min(100, volatility), "Extreme income volatility - possible money laundering"
        elif volatility > 30:
            return min(100, volatility * 1.5), "High income volatility - requires investigation"
        elif volatility > 15:
            return min(100, volatility * 1.2), "Moderate income volatility"
        else:
            return max(10, volatility), "Normal income volatility"
    
    def calculate_family_expense_risk(self, family_size: int, declared_income: float) -> Tuple[float, str]:
        base_expense_per_member = 15000
        total_expected_expense = family_size * base_expense_per_member * 12
        
        if declared_income == 0:
            return 95, "Zero income with family - highly suspicious"
        
        expense_ratio = total_expected_expense / declared_income
        
        if expense_ratio > 1.5:
            return 90, f"Family expenses ({family_size} members) far exceed declared income"
        elif expense_ratio > 1.2:
            return 70, f"Family expenses ({family_size} members) exceed declared income"
        elif expense_ratio > 0.9:
            return 50, f"Family expenses ({family_size} members) nearly match income"
        elif expense_ratio > 0.6:
            return 30, f"Reasonable income for family size of {family_size}"
        else:
            return 15, f"Income comfortably supports family of {family_size}"
    
    def calculate_loan_history_risk(self, loan_status: str) -> Tuple[float, str]:
        for loan_type in LOAN_STATUS_TYPES:
            if loan_type["status"] == loan_status:
                return loan_type["risk_score"], loan_type["description"]
        return 30, "Unknown loan status"
    
    def calculate_electricity_anomaly_vendor(self, electricity_kwh: float, vendor_type: str) -> Tuple[float, str]:
        benchmarks = BUSINESS_BENCHMARKS.get(vendor_type, BUSINESS_BENCHMARKS.get("Street Vendor - Food", {}))
        
        normal_max = 100
        if vendor_type in ["Small Dhaba", "Tea Stall"]:
            normal_max = 300
        elif vendor_type in ["Kiosk/Booth"]:
            normal_max = 200
        
        if electricity_kwh > normal_max * 3:
            return 95, f"Electricity usage ({electricity_kwh} kWh) is factory-level for {vendor_type} - major red flag"
        elif electricity_kwh > normal_max * 2:
            return 75, f"Electricity usage ({electricity_kwh} kWh) unusually high for {vendor_type}"
        elif electricity_kwh > normal_max * 1.5:
            return 50, f"Electricity usage ({electricity_kwh} kWh) moderately high for {vendor_type}"
        elif electricity_kwh > normal_max:
            return 30, f"Electricity usage ({electricity_kwh} kWh) slightly elevated for {vendor_type}"
        else:
            return 10, f"Normal electricity usage for {vendor_type}"
    
    def calculate_migration_distance_risk(self, distance_km: float) -> Tuple[float, str]:
        for bracket_name, bracket_data in MIGRATION_DISTANCE_BRACKETS.items():
            if bracket_data["range_km"][0] <= distance_km < bracket_data["range_km"][1]:
                return bracket_data["risk_score"], bracket_data["description"]
        return 50, "Unknown migration distance"
    
    def calculate_income_pattern_risk(self, income_pattern: str) -> Tuple[float, str]:
        pattern_scores = {p["pattern"]: (p["risk_score"], p["description"]) for p in INCOME_PATTERN_TYPES}
        if income_pattern in pattern_scores:
            return pattern_scores[income_pattern]
        return 25, "Unknown income pattern"
    
    def analyze_enhanced_vendor(self, vendor_data: Dict) -> Dict:
        indicators = []
        scores = {}
        total_score = 0
        weights = {
            "age": 0.11,
            "income_volatility": 0.13,
            "family_expense": 0.11,
            "location": 0.12,
            "customer_density": 0.07,
            "loan_history": 0.11,
            "electricity": 0.12,
            "migration": 0.13,
            "income_pattern": 0.10
        }
        
        age = vendor_data.get("vendor_age", 35)
        age_score, age_desc = self.calculate_age_risk_score(age)
        scores["age_risk"] = age_score
        if age_score >= 70:
            indicators.append(f"Age Risk: {age_desc}")
        total_score += age_score * weights["age"]
        
        monthly_incomes = []
        for key in ["monthly_income_month1", "monthly_income_month2", "monthly_income_month3"]:
            if vendor_data.get(key):
                monthly_incomes.append(vendor_data[key])
        
        if monthly_incomes:
            volatility_score, volatility_desc = self.calculate_income_volatility(monthly_incomes)
            scores["income_volatility"] = volatility_score
            if volatility_score >= 30:
                indicators.append(f"Income Volatility: {volatility_desc}")
            total_score += volatility_score * weights["income_volatility"]
        
        family_size = vendor_data.get("family_size", 4)
        declared_income = sum(monthly_incomes) / len(monthly_incomes) * 12 if monthly_incomes else vendor_data.get("declared_revenue", 0)
        family_score, family_desc = self.calculate_family_expense_risk(family_size, declared_income)
        scores["family_expense_risk"] = family_score
        if family_score >= 50:
            indicators.append(f"Family Expense: {family_desc}")
        total_score += family_score * weights["family_expense"]
        
        location_type = vendor_data.get("shop_location_type", "Residential Area")
        location_data = LOCATION_DENSITY_TYPES.get(location_type, {"customer_density": 5, "risk_multiplier": 1.0})
        location_score = location_data.get("customer_density", 5) * 10 * location_data.get("risk_multiplier", 1.0)
        scores["location_risk"] = min(100, location_score)
        if location_score >= 70:
            indicators.append(f"High-traffic location ({location_type}) - increased cash flow risk")
        total_score += min(100, location_score) * weights["location"]
        
        customer_density = vendor_data.get("customer_density_score", 5)
        density_score = customer_density * 10
        scores["customer_density_risk"] = density_score
        if customer_density >= 8:
            indicators.append(f"Very high customer density ({customer_density}/10) - cash verification difficult")
        total_score += density_score * weights["customer_density"]
        
        loan_status = vendor_data.get("loan_status", "pending")
        loan_score, loan_desc = self.calculate_loan_history_risk(loan_status)
        scores["loan_history_risk"] = loan_score
        if loan_score >= 50:
            indicators.append(f"Loan Status: {loan_desc}")
        total_score += loan_score * weights["loan_history"]
        
        electricity_kwh = vendor_data.get("electricity_usage_kwh", 0)
        vendor_type = vendor_data.get("vendor_type", "Street Vendor - Food")
        elec_score, elec_desc = self.calculate_electricity_anomaly_vendor(electricity_kwh, vendor_type)
        scores["electricity_anomaly"] = elec_score
        if elec_score >= 50:
            indicators.append(f"Electricity Anomaly: {elec_desc}")
        total_score += elec_score * weights["electricity"]
        
        migration_km = vendor_data.get("migration_distance_km", 0)
        migration_score, migration_desc = self.calculate_migration_distance_risk(migration_km)
        scores["migration_risk"] = migration_score
        if migration_score >= 50:
            indicators.append(f"Migration Risk: {migration_desc}")
        total_score += migration_score * weights["migration"]
        
        income_pattern = vendor_data.get("income_pattern_trend", "stable")
        pattern_score, pattern_desc = self.calculate_income_pattern_risk(income_pattern)
        scores["income_pattern_risk"] = pattern_score
        if pattern_score >= 60:
            indicators.append(f"Income Pattern: {pattern_desc}")
        total_score += pattern_score * weights["income_pattern"]
        
        if total_score >= 80:
            risk_level = "CRITICAL"
        elif total_score >= 65:
            risk_level = "VERY HIGH"
        elif total_score >= 50:
            risk_level = "HIGH"
        elif total_score >= 35:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"
        
        recommendation = self._get_enhanced_vendor_recommendation(risk_level, indicators)
        
        return {
            "overall_enhanced_score": round(total_score, 2),
            "risk_level": risk_level,
            "individual_scores": scores,
            "indicators": indicators,
            "recommendation": recommendation,
            "vendor_name": vendor_data.get("vendor_name", "Unknown"),
            "vendor_type": vendor_type
        }
    
    def _get_enhanced_vendor_recommendation(self, risk_level: str, indicators: List[str]) -> str:
        if risk_level == "CRITICAL":
            return """URGENT ACTION REQUIRED:
1. Immediate field verification under Section 133A
2. Request complete bank statements for last 3 years
3. Verify electricity connection ownership and usage
4. Cross-reference with migration records
5. Coordinate with local police for identity verification
6. Consider provisional attachment under Section 281B"""
        elif risk_level == "VERY HIGH":
            return """HIGH PRIORITY INVESTIGATION:
1. Schedule surprise physical verification
2. Request bank statements and transaction history
3. Verify family members' assets and income
4. Cross-check loan applications with bank records
5. Verify electricity bill ownership"""
        elif risk_level == "HIGH":
            return """ENHANCED SCRUTINY:
1. Request supporting documents for income claims
2. Verify location ownership/rental agreement
3. Cross-reference with GST returns if applicable
4. Schedule follow-up verification in 30 days"""
        elif risk_level == "MODERATE":
            return """STANDARD VERIFICATION:
1. Periodic monitoring recommended
2. Request income proof documents
3. Update records with current status
4. Schedule routine review in 60 days"""
        else:
            return """LOW RISK:
1. Standard periodic monitoring
2. Maintain current records
3. No immediate action required"""
    
    def detect_shell_company(self, business_data: Dict) -> Dict:
        indicators = []
        shell_score = 0
        
        benchmarks = BUSINESS_BENCHMARKS.get(business_data["business_type"], BUSINESS_BENCHMARKS["Small Shop"])
        expected_elec = business_data["total_land_sqft"] * np.mean(benchmarks["electricity_kwh_per_sqft"])
        actual_elec = business_data["electricity_consumption_kwh"]
        
        if actual_elec < expected_elec * 0.2:
            indicators.append("Extremely low electricity consumption - possible ghost office")
            shell_score += 30
        
        expected_emp = business_data["num_outlets"] * np.mean(benchmarks["employees_per_outlet"])
        actual_emp = business_data["num_employees"]
        
        if actual_emp < max(expected_emp * 0.1, 3):
            indicators.append("Minimal employee count - paper company indicator")
            shell_score += 25
        
        expected_rev = business_data["total_land_sqft"] * np.mean(benchmarks["revenue_per_sqft"])
        actual_rev = business_data["declared_revenue"]
        
        if actual_rev > expected_rev * 3 and actual_elec < expected_elec * 0.3:
            indicators.append("High revenue with low operational footprint")
            shell_score += 35
        
        if business_data.get("years_in_operation", 5) <= 2 and actual_rev > 10000000:
            indicators.append("New company with unusually high revenue")
            shell_score += 20
        
        return {
            "is_likely_shell": shell_score >= 50,
            "shell_score": min(100, shell_score),
            "indicators": indicators,
            "fraud_type": "shell_company"
        }
    
    def detect_money_laundering(self, business_data: Dict) -> Dict:
        indicators = []
        ml_score = 0
        
        benchmarks = BUSINESS_BENCHMARKS.get(business_data["business_type"], BUSINESS_BENCHMARKS["Small Shop"])
        expected_rev = business_data["total_land_sqft"] * np.mean(benchmarks["revenue_per_sqft"])
        actual_rev = business_data["declared_revenue"]
        
        if actual_rev > expected_rev * 4:
            indicators.append("Revenue significantly exceeds business capacity - possible money integration")
            ml_score += 30
        
        cash_intensive_types = ["Restaurant/Food Service", "Jewelry/Gold Business", "Small Shop", "Real Estate Developer"]
        cash_intensive_types.extend(SMALL_VENDOR_TYPES)
        
        if business_data["business_type"] in cash_intensive_types and actual_rev > expected_rev * 2:
            indicators.append("Cash-intensive business with unusually high revenue")
            ml_score += 25
        
        tycoon_level = business_data.get("tycoon_connection_level", "None")
        if tycoon_level in ["Close Business Partner", "Family/Direct Relationship"]:
            if actual_rev > expected_rev * 1.5:
                indicators.append("High-risk connections with inflated revenue")
                ml_score += 30
        
        return {
            "is_likely_laundering": ml_score >= 50,
            "laundering_score": min(100, ml_score),
            "indicators": indicators,
            "fraud_type": "money_laundering"
        }
    
    def detect_black_money(self, business_data: Dict) -> Dict:
        indicators = []
        bm_score = 0
        
        benchmarks = BUSINESS_BENCHMARKS.get(business_data["business_type"], BUSINESS_BENCHMARKS["Small Shop"])
        expected_rev = business_data["total_land_sqft"] * np.mean(benchmarks["revenue_per_sqft"])
        actual_rev = business_data["declared_revenue"]
        
        if actual_rev < expected_rev * 0.4:
            indicators.append("Significantly under-reported revenue - likely cash hoarding")
            bm_score += 35
        
        actual_tax_rate = business_data["declared_tax_paid"] / max(actual_rev, 1)
        expected_tax = np.mean(benchmarks["expected_tax_rate"])
        if actual_tax_rate < expected_tax * 0.3:
            indicators.append("Extremely low effective tax rate")
            bm_score += 25
        
        total_land_value = business_data["total_land_sqft"] * business_data["land_rate_per_sqft"]
        if total_land_value > actual_rev * 10:
            indicators.append("Asset value far exceeds declared income capacity")
            bm_score += 30
        
        land_rate_range = LAND_RATES_BY_REGION.get(business_data["region"], (1000, 10000))
        if business_data["land_rate_per_sqft"] < land_rate_range[0] * 0.4:
            indicators.append("Severely undervalued land - possible benami property")
            bm_score += 25
        
        return {
            "is_likely_black_money": bm_score >= 50,
            "black_money_score": min(100, bm_score),
            "indicators": indicators,
            "fraud_type": "black_money"
        }
    
    def detect_circular_trading(self, business_data: Dict) -> Dict:
        indicators = []
        ct_score = 0
        
        benchmarks = BUSINESS_BENCHMARKS.get(business_data["business_type"], BUSINESS_BENCHMARKS["Small Shop"])
        expected_rev = business_data["total_land_sqft"] * np.mean(benchmarks["revenue_per_sqft"])
        actual_rev = business_data["declared_revenue"]
        
        if actual_rev > expected_rev * 5:
            indicators.append("Revenue massively exceeds operational capacity - possible fake invoices")
            ct_score += 35
        
        if business_data["business_type"] == "Import/Export Trading":
            if actual_rev > expected_rev * 3:
                indicators.append("Trading business with inflated transactions")
                ct_score += 30
        
        if business_data.get("years_in_operation", 5) <= 3 and actual_rev > 50000000:
            indicators.append("New entity with massive transaction volume")
            ct_score += 25
        
        return {
            "is_likely_circular": ct_score >= 50,
            "circular_score": min(100, ct_score),
            "indicators": indicators,
            "fraud_type": "circular_trading"
        }
    
    def detect_benami_property(self, business_data: Dict) -> Dict:
        indicators = []
        bp_score = 0
        
        actual_rev = business_data["declared_revenue"]
        land_value = business_data["total_land_sqft"] * business_data["land_rate_per_sqft"]
        
        if land_value > actual_rev * 15:
            indicators.append("Property value grossly disproportionate to income")
            bp_score += 35
        
        land_rate_range = LAND_RATES_BY_REGION.get(business_data["region"], (1000, 10000))
        if business_data["land_rate_per_sqft"] < land_rate_range[0] * 0.3:
            indicators.append("Land significantly undervalued vs market rates")
            bp_score += 30
        
        if business_data.get("tycoon_connection_level") in ["Close Business Partner", "Family/Direct Relationship"]:
            indicators.append("High-risk political/tycoon connections with property")
            bp_score += 25
        
        return {
            "is_likely_benami": bp_score >= 50,
            "benami_score": min(100, bp_score),
            "indicators": indicators,
            "fraud_type": "benami_property"
        }
    
    def analyze_business(self, business_data: Dict) -> Dict:
        business_df = pd.DataFrame([business_data])
        features = self._extract_features(business_df)
        scaled_features = self.scaler.transform(features)
        
        if_score = self.isolation_forest.decision_function(scaled_features)[0]
        if_anomaly = (1 - (if_score + 0.5)) * 100
        
        rf_proba = self.random_forest.predict_proba(scaled_features)[0][1] * 100
        
        if self.xgboost_model:
            xgb_proba = self.xgboost_model.predict_proba(scaled_features)[0][1] * 100
            ml_score = (if_anomaly * 0.3 + rf_proba * 0.35 + xgb_proba * 0.35)
        else:
            ml_score = (if_anomaly * 0.4 + rf_proba * 0.6)
        
        shell_result = self.detect_shell_company(business_data)
        ml_result = self.detect_money_laundering(business_data)
        bm_result = self.detect_black_money(business_data)
        ct_result = self.detect_circular_trading(business_data)
        bp_result = self.detect_benami_property(business_data)
        
        pattern_boost = 0
        matched_patterns = []
        
        for result in [shell_result, ml_result, bm_result, ct_result, bp_result]:
            if result.get("shell_score", 0) >= 50 or result.get("laundering_score", 0) >= 50 or \
               result.get("black_money_score", 0) >= 50 or result.get("circular_score", 0) >= 50 or \
               result.get("benami_score", 0) >= 50:
                pattern_score = max(
                    result.get("shell_score", 0),
                    result.get("laundering_score", 0),
                    result.get("black_money_score", 0),
                    result.get("circular_score", 0),
                    result.get("benami_score", 0)
                )
                pattern_boost += pattern_score * 0.15
                matched_patterns.append({
                    "type": FRAUD_TYPES.get(result["fraud_type"], {}).get("name", result["fraud_type"]),
                    "score": pattern_score,
                    "indicators": result.get("indicators", [])
                })
        
        final_score = min(100, ml_score + pattern_boost)
        
        if final_score >= 80:
            risk_level = "CRITICAL"
        elif final_score >= 60:
            risk_level = "VERY HIGH"
        elif final_score >= 40:
            risk_level = "HIGH"
        elif final_score >= 25:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"
        
        risk_factors = self._identify_risk_factors(business_data, {
            "shell": shell_result,
            "money_laundering": ml_result,
            "black_money": bm_result,
            "circular_trading": ct_result,
            "benami_property": bp_result
        })
        
        similar_cases = get_similar_fraud_cases(matched_patterns)
        
        recommendation = self._generate_recommendation(risk_level, matched_patterns, risk_factors)
        
        return {
            "fraud_probability": round(final_score, 2),
            "risk_level": risk_level,
            "ml_score": round(ml_score, 2),
            "risk_factors": risk_factors,
            "matched_fraud_patterns": matched_patterns,
            "similar_cases": similar_cases,
            "recommendation": recommendation,
            "anomaly_scores": {
                "isolation_forest": round(if_anomaly, 2),
                "random_forest": round(rf_proba, 2),
                "xgboost": round(xgb_proba, 2) if self.xgboost_model else None
            },
            "detailed_analysis": {
                "shell_company": shell_result,
                "money_laundering": ml_result,
                "black_money": bm_result,
                "circular_trading": ct_result,
                "benami_property": bp_result
            }
        }
    
    def _identify_risk_factors(self, business_data: Dict, detection_results: Dict) -> List[Dict]:
        risk_factors = []
        
        benchmarks = BUSINESS_BENCHMARKS.get(business_data["business_type"], BUSINESS_BENCHMARKS["Small Shop"])
        
        expected_elec = business_data["total_land_sqft"] * np.mean(benchmarks["electricity_kwh_per_sqft"])
        actual_elec = business_data["electricity_consumption_kwh"]
        elec_ratio = actual_elec / max(expected_elec, 1)
        
        if elec_ratio < 0.3:
            risk_factors.append({
                "factor": "Electricity Consumption Anomaly",
                "severity": "HIGH",
                "description": f"Only {elec_ratio*100:.1f}% of expected electricity usage - indicates minimal operations"
            })
        elif elec_ratio > 2.5:
            risk_factors.append({
                "factor": "Electricity Consumption Anomaly",
                "severity": "MEDIUM",
                "description": f"{elec_ratio*100:.1f}% of expected usage - possible undeclared operations"
            })
        
        expected_rev = business_data["total_land_sqft"] * np.mean(benchmarks["revenue_per_sqft"])
        actual_rev = business_data["declared_revenue"]
        rev_ratio = actual_rev / max(expected_rev, 1)
        
        if rev_ratio > 3:
            risk_factors.append({
                "factor": "Revenue Anomaly",
                "severity": "HIGH",
                "description": f"Revenue is {rev_ratio:.1f}x expected - possible fake invoices or money integration"
            })
        elif rev_ratio < 0.4:
            risk_factors.append({
                "factor": "Revenue Anomaly",
                "severity": "HIGH",
                "description": f"Revenue is only {rev_ratio*100:.1f}% of expected - likely under-reporting"
            })
        
        actual_tax_rate = business_data["declared_tax_paid"] / max(actual_rev, 1)
        expected_tax = np.mean(benchmarks["expected_tax_rate"])
        
        if actual_tax_rate < expected_tax * 0.5:
            risk_factors.append({
                "factor": "Tax Rate Anomaly",
                "severity": "HIGH",
                "description": f"Effective tax rate {actual_tax_rate*100:.1f}% is significantly below expected {expected_tax*100:.1f}%"
            })
        
        expected_emp = business_data["num_outlets"] * np.mean(benchmarks["employees_per_outlet"])
        actual_emp = business_data["num_employees"]
        
        if actual_emp < expected_emp * 0.2:
            risk_factors.append({
                "factor": "Employee Count Anomaly",
                "severity": "MEDIUM",
                "description": f"Only {actual_emp} employees vs expected {expected_emp:.0f} - paper company indicator"
            })
        
        if business_data.get("tycoon_connection_level") in ["Close Business Partner", "Family/Direct Relationship"]:
            risk_factors.append({
                "factor": "High-Risk Political Connection",
                "severity": "HIGH",
                "description": f"Direct connection to business tycoons/politicians - enhanced scrutiny required"
            })
        
        return risk_factors
    
    def _generate_recommendation(self, risk_level: str, matched_patterns: List[Dict], risk_factors: List[Dict]) -> str:
        if risk_level == "CRITICAL":
            return """CRITICAL RISK - IMMEDIATE ACTION REQUIRED:
1. Initiate comprehensive investigation under Section 132 (Search and Seizure)
2. Coordinate with Enforcement Directorate for PMLA implications
3. Request forensic audit of all financial records
4. Consider provisional attachment under Section 281B
5. Report to Financial Intelligence Unit-India (FIU-IND)
6. Cross-verify with GST, ROC, and bank records immediately"""
        
        elif risk_level == "VERY HIGH":
            return """VERY HIGH RISK - PRIORITY INVESTIGATION:
1. Issue notice under Section 142(1) for detailed information
2. Request bank statements and transaction records for last 3 years
3. Conduct surprise verification under Section 133A
4. Cross-verify with GST returns and TDS records
5. Verify physical existence and operations
6. Consider appointing special auditor under Section 142(2A)"""
        
        elif risk_level == "HIGH":
            return """HIGH RISK - ENHANCED SCRUTINY REQUIRED:
1. Request additional documentation for verification
2. Cross-verify declared income with Form 26AS
3. Schedule field verification within 30 days
4. Verify bank transactions and deposits
5. Check for connected entities and related party transactions"""
        
        elif risk_level == "MODERATE":
            return """MODERATE RISK - STANDARD VERIFICATION:
1. Review filed returns for consistency
2. Request supporting documents for major expenses
3. Schedule routine verification
4. Monitor for future anomalies"""
        
        else:
            return """LOW RISK - ROUTINE MONITORING:
1. Standard periodic review
2. No immediate action required
3. Maintain regular audit schedule"""
