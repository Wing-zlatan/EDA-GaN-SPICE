from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gan_agent.model_provider import provider_settings


class DeepSeekProvider(unittest.TestCase):
    def test_default_uses_deepseek_credentials_and_reasoning(self):
        settings = provider_settings({})
        self.assertEqual(settings["name"], "deepseek")
        self.assertEqual(settings["key_env"], "DEEPSEEK_API_KEY")
        self.assertEqual(settings["base_url"], "https://api.deepseek.com")
        self.assertEqual(settings["thinking"]["extra_body"]["thinking"]["type"], "enabled")
        self.assertEqual(settings["summary"]["extra_body"]["thinking"]["type"], "disabled")

    def test_deepseek_models_keep_the_configured_endpoint(self):
        for model in ("deepseek-flash", "deepseek-v4-pro"):
            with self.subTest(model=model):
                settings = provider_settings({"model": model, "provider": "deepseek",
                                              "base_url": "https://api.deepseek.com/v1"})
                self.assertEqual(settings["key_env"], "DEEPSEEK_API_KEY")
                self.assertEqual(settings["base_url"], "https://api.deepseek.com/v1")

    def test_other_models_and_providers_are_rejected(self):
        for config in ({"model": "qwen3.8-max"}, {"provider": "dashscope"},
                       {"model": "qwen3.8-max", "provider": "deepseek"}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    provider_settings(config)


if __name__ == "__main__":
    unittest.main()
