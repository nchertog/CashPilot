import unittest
import os
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def click_label(app, label):
    index = next(i for i, button in enumerate(app.button) if button.label == label)
    app.button[index].click().run()


class CashPilotAppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertEqual(len(self.app.exception), 0)

    def test_three_home_actions_demo_navigation_and_workspace_return(self):
        self.assertEqual([self.app.button[i].label for i in range(2)], ["Create a Forecast", "Try a Demo"])
        click_label(self.app, "Try a Demo")
        self.assertEqual(self.app.session_state["active_dataset"], "demo")
        count = len(self.app.session_state["transactions"])
        self.assertEqual(count, 5)
        for days in [30, 60, 90, 150, 365]:
            self.app.slider(key="setting_days").set_value(days).run()
            self.assertEqual(len(self.app.session_state["transactions"]), count)
            self.assertEqual(len(self.app.exception), 0)
        for page in ["Transactions", "Scenario Analysis", "AI Analyst", "Overview"]:
            self.app.button(key=f"nav_{page}").click().run()
            self.assertEqual(self.app.session_state["page"], page)
            self.assertEqual(len(self.app.session_state["transactions"]), count)
            self.assertEqual(len(self.app.exception), 0)
        self.app.button(key="logo_home").click().run()
        self.assertEqual(self.app.session_state["page"], "Home")
        self.assertEqual(len(self.app.session_state["transactions"]), count)
        click_label(self.app, "Create a Forecast")
        self.assertEqual(self.app.session_state["active_dataset"], "manual")
        self.assertEqual(self.app.session_state["page"], "Transactions")
        self.assertTrue(self.app.session_state["transactions"].empty)
        self.assertIsNone(self.app.session_state["pending_dataset"])

    def test_first_csv_upload_maps_then_opens_forecast(self):
        csv = (b"Expected day,Payer,Item,Value,Interval\n"
               b"4,Arbor Echo Works,Invoice A,900,0\n"
               b"33,Arbor Echo Works,Invoice B,500,0\n"
               b"14,,Payroll,-300,14\n")
        self.app.get("file_uploader")[0].set_value(("smallco.csv", csv, "text/csv")).run()
        self.assertEqual(len(self.app.exception), 0)
        self.app.button(key="home_stage").click().run()
        self.assertEqual(self.app.session_state["active_dataset"], "csv")
        self.assertEqual(self.app.session_state["page"], "Overview")
        self.assertEqual(len(self.app.session_state["transactions"]), 3)
        self.assertEqual(self.app.session_state["customers"]["name"].tolist(), ["Arbor Echo Works"])

    def test_reimport_replaces_data_and_switch_confirmation_preserves_until_confirmed(self):
        csv = b"day,customer,description,amount\n8,Orchard Bench Co,Invoice 1,7400\n"
        self.app.get("file_uploader")[0].set_value(("orchard.csv", csv, "text/csv")).run()
        self.app.button(key="home_stage").click().run()
        self.assertEqual(self.app.session_state["active_dataset"], "csv")
        self.assertEqual(len(self.app.session_state["transactions"]), 1)
        self.app.button(key="logo_home").click().run()
        self.app.get("file_uploader")[0].set_value(("orchard-again.csv", csv, "text/csv")).run()
        self.app.button(key="home_stage").click().run()
        self.assertIsNotNone(self.app.session_state["pending_dataset"])
        self.assertEqual(len(self.app.session_state["transactions"]), 1)
        click_label(self.app, "Switch forecast")
        self.assertEqual(len(self.app.session_state["transactions"]), 1)
        self.assertEqual(len(self.app.exception), 0)

    def test_empty_and_invalid_csv_show_messages_without_tracebacks(self):
        self.app.get("file_uploader")[0].set_value(("blank.csv", b"", "text/csv")).run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertIn("CSV is empty", self.app.error[0].value)
        bad = b"day,description,amount\n1,Invoice,not-money\n"
        self.app.get("file_uploader")[0].set_value(("bad.csv", bad, "text/csv")).run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertTrue(any("numeric amount" in e.value for e in self.app.error))

    def test_manual_create_customer_invoice_delete_and_switch_to_demo(self):
        click_label(self.app, "Create a Forecast")
        self.assertEqual(self.app.session_state["page"], "Transactions")
        self.assertEqual(self.app.session_state["active_dataset"], "manual")
        self.app.text_input[0].set_value("Fern & Field LLC")
        click_label(self.app, "Add customer")
        self.assertEqual(self.app.session_state["customers"]["name"].tolist(), ["Fern & Field LLC"])
        self.app.number_input[0].set_value(25)
        self.app.number_input[1].set_value(1200)
        self.app.text_input[1].set_value("Invoice 1")
        self.app.selectbox[0].set_value("Fern & Field LLC")
        click_label(self.app, "Add cash flow")
        self.assertEqual(len(self.app.session_state["transactions"]), 1)
        self.app.multiselect[0].set_value(["Fern & Field LLC"]).run()
        click_label(self.app, "Review customer deletion")
        self.assertEqual(len(self.app.session_state["customers"]), 1)
        click_label(self.app, "Delete selected")
        self.assertEqual(len(self.app.session_state["customers"]), 0)
        self.assertEqual(len(self.app.session_state["transactions"]), 0)
        self.assertEqual(len(self.app.exception), 0)

    def test_scenario_and_ai_pages_keep_original_forecast(self):
        click_label(self.app, "Try a Demo")
        original=self.app.session_state["transactions"].copy(deep=True)
        self.app.button(key="nav_Scenario Analysis").click().run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertTrue(any("Forecast comparison" in x.value for x in self.app.markdown))
        self.app.button(key="nav_AI Analyst").click().run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertFalse(self.app.session_state["ai_consent"])
        self.assertEqual(len(original),len(self.app.session_state["transactions"]))
        self.assertTrue(original.equals(self.app.session_state["transactions"]))

        self.app.button(key="logo_home").click().run()
        click_label(self.app, "Try a Demo")
        self.assertEqual(self.app.session_state["active_dataset"], "demo")
        self.assertEqual(len(self.app.session_state["customers"]), 3)
        self.assertEqual(len(self.app.exception), 0)

    def test_public_ai_is_disabled_and_simulation_cache_is_session_local(self):
        with patch.dict(os.environ, {"CASHPILOT_PUBLIC_RELEASE": "true", "GEMINI_API_KEY": "test-only"}):
            public_app = AppTest.from_file(APP_PATH, default_timeout=30).run()
            click_label(public_app, "Try a Demo")
            public_app.button(key="nav_AI Analyst").click().run()
            self.assertTrue(any("Gemini is off in this public release" in item.value for item in public_app.markdown))
            self.assertEqual(len(public_app.chat_input), 0)
            self.assertEqual(len(public_app.checkbox), 0)
            self.assertEqual(len(public_app.exception), 0)

        first = AppTest.from_file(APP_PATH, default_timeout=30).run()
        click_label(first, "Try a Demo")
        first_cache = first.session_state["simulation_cache"]
        second = AppTest.from_file(APP_PATH, default_timeout=30).run()
        click_label(second, "Try a Demo")
        second_cache = second.session_state["simulation_cache"]
        self.assertIsNot(first_cache, second_cache)

    def test_local_demo_has_free_text_chat_and_optional_suggestions(self):
        with patch.dict(os.environ, {"CASHPILOT_PUBLIC_RELEASE": "false",
                                    "CASHPILOT_GEMINI_PAID_SERVICE": "false",
                                    "GEMINI_API_KEY": "test-only-not-a-real-key"}):
            local_app = AppTest.from_file(APP_PATH, default_timeout=30).run()
            click_label(local_app, "Try a Demo")
            local_app.button(key="nav_AI Analyst").click().run()
            self.assertEqual(len(local_app.exception), 0)
            self.assertEqual(len(local_app.chat_input), 1)
            self.assertEqual(local_app.chat_input[0].placeholder,
                             "Ask a financial question about this forecast…")
            suggested = [button.label for button in local_app.button if button.key.startswith("ai_suggest_")]
            self.assertEqual(len(suggested), 4)
            self.assertTrue(any("ask any question" in item.value.casefold() for item in local_app.info))
            # Consent is still required before an actual request can be submitted.
            self.assertFalse(local_app.session_state["ai_consent"])


if __name__ == "__main__":
    unittest.main()

