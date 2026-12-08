"""Smoke tests verifying app.py renders every test date x model, tabs, and What-if controls."""

import datetime
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


def test_app_loads_all_dates_and_models():
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    fc = pd.read_csv("results/forecasts.csv")
    test_days = sorted(fc[fc["weather_scenario"] == "noisy_forecast"]["day"].unique().tolist())
    models = ["Blend", "SeasonalBaseline", "LightGBM", "ChronosBolt"]

    at = AppTest.from_file(app_path, default_timeout=15).run()
    assert not at.exception

    for model_name in models:
        at.selectbox(key="selected_model").select(model_name)
        for day_str in test_days:
            at.date_input(key="selected_day_input").set_value(
                datetime.date.fromisoformat(day_str)
            ).run()
            assert not at.exception, (
                f"App raised exception on {day_str} x {model_name}: {at.exception}"
            )


def test_app_tabs_and_whatif_smoke():
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception
    assert at.session_state["active_tab"] == "Forecast"

    # Toggle What-if scenarios on an unusual day (Christmas Eve)
    at.date_input(key="selected_day_input").set_value(datetime.date(2012, 12, 24)).run()
    assert not at.exception
    for factor in ("Rain", "Temp +8°C", "Holiday"):
        at.segmented_control[0].set_value(factor).run()
        assert not at.exception

    # Switch across all navigation buttons in the fixed header
    at.button(key="nav_tab_model_comparison").click().run()
    assert not at.exception
    assert at.session_state["active_tab"] == "Model comparison"
    assert any("Best model: Blend" in s.value for s in at.success)

    at.button(key="nav_tab_validation_and_audit").click().run()
    assert not at.exception
    assert at.session_state["active_tab"] == "Validation & audit"

    at.button(key="nav_tab_forecast").click().run()
    assert not at.exception
    assert at.session_state["active_tab"] == "Forecast"
