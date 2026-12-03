import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["SENTINELX_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")

from sentinelx import engine, features, text  # noqa: E402
from sentinelx.model import LogisticModel, roc_auc  # noqa: E402


class FeatureTests(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(features.levenshtein("paypal", "paypa1"), 1)
        self.assertEqual(features.levenshtein("abc", "abc"), 0)

    def test_ip_and_at(self):
        f = features.extract("http://1.2.3.4/login@evil")
        self.assertEqual(f["is_ip_host"], 1)
        self.assertEqual(f["has_at"], 1)

    def test_typosquat_and_legit(self):
        self.assertEqual(features.extract("https://paypa1.com/x")["brand_typo"], 1)
        self.assertEqual(features.extract("https://paypal.com/x")["brand_typo"], 0)

    def test_vector_length(self):
        self.assertEqual(len(features.vectorize("example.com")), len(features.FEATURE_NAMES))


class ModelTests(unittest.TestCase):
    def test_learns_simple_rule(self):
        X = [[0.0] * len(features.FEATURE_NAMES) for _ in range(100)]
        y = [0] * 50 + [1] * 50
        for i in range(50, 100):
            X[i][0] = 5.0
        m = LogisticModel().fit(X, y, epochs=30)
        self.assertGreater(m.evaluate(X, y)["accuracy"], 0.95)

    def test_auc_perfect(self):
        self.assertEqual(roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)


class EngineTests(unittest.TestCase):
    def test_phishing_vs_legit(self):
        bad = engine.analyse_url("http://hdfcbank-kyc-4821.xyz/update?otp=482913", log=False)
        good = engine.analyse_url("https://www.wikipedia.org/", log=False)
        self.assertEqual(bad["verdict"], "phishing")
        self.assertEqual(good["verdict"], "safe")
        self.assertTrue(bad["factors"])

    def test_text_analysis(self):
        msg = "URGENT! Your SBI account will be blocked. Update KYC at http://sbi-kyc.top/x and share OTP"
        r = engine.analyse_text(msg, log=False)
        self.assertEqual(r["verdict"], "phishing")
        self.assertTrue(r["cues"])
        self.assertEqual(len(r["urls"]), 1)

    def test_benign_text(self):
        r = engine.analyse_text("Lunch at 1pm? See notes at https://github.com/", log=False)
        self.assertEqual(r["verdict"], "safe")

    def test_url_extraction(self):
        self.assertEqual(text.extract_urls("go to www.a.com/x, or http://b.in."),
                         ["www.a.com/x", "http://b.in"])


class IndicTests(unittest.TestCase):
    def test_telugu_scam(self):
        msg = "అత్యవసరం! మీ SBI ఖాతా బ్లాక్ అవుతుంది. వెంటనే కేవైసీ అప్డేట్ చేయండి: http://sbi-kyc.top/x మరియు ఓటీపీ చెప్పండి"
        r = engine.analyse_text(msg, log=False)
        self.assertEqual(r["verdict"], "phishing")
        self.assertIn("KYC / verification pressure", r["cues"])

    def test_hindi_scam_without_link(self):
        msg = "बधाई हो! आपने लॉटरी जीता है। तुरंत अपना ओटीपी और पासवर्ड भेजें"
        r = engine.analyse_text(msg, log=False)
        self.assertNotEqual(r["verdict"], "safe")
        self.assertIn("Prize / reward bait", r["cues"])

    def test_normal_telugu_is_safe(self):
        r = engine.analyse_text("రేపు సాయంత్రం కలుద్దాం, భోజనానికి రండి", log=False)
        self.assertEqual(r["verdict"], "safe")
        self.assertEqual(r["cues"], [])


if __name__ == "__main__":
    unittest.main()
