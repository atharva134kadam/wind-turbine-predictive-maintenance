# General predictive maintenance procedure
1. Confirm the alarm: review anomaly score trend, top contributing sensors (SHAP), and remaining useful life interval.
2. Decide urgency: if lower bound of RUL interval is below planned visit date, schedule an urgent visit; otherwise add to next planned maintenance window.
3. Check weather window: wind speed below crane / climbing limit for the planned day.
4. Prepare work order: fault hypothesis, sensors involved, inspection steps, spare parts, crew size, safety measures.
5. After repair: verify anomaly score returns below threshold for at least 72 hours; record findings for model retraining.
