# Sri Lanka Dengue Early-Warning (prototype)

Forecasts weekly dengue cases per district 2, 4 and 8 weeks ahead and gives a
Low/Medium/High outbreak risk level.

**Data:** weekly district cases (Epidemiology Unit, via the denguedatahub R package),
rainfall and temperature (Open-Meteo), 2006-2025.
**Models:** naive baseline vs XGBoost (regression) and XGBoost classifier (risk).
**Validation:** time-based split (train < 2023, test 2023-2025).

Educational prototype, not for medical or official decisions.
