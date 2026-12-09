import unittest
import importlib.util


class ExecutionIdentityTest(unittest.TestCase):
    def test_signature_changes_with_code_model_or_data(self):
        self.assertIsNotNone(importlib.util.find_spec('execution_identity'))
        from execution_identity import signature
        original={'code':'a','model':'m','data':'d'}
        self.assertEqual(signature(original),signature(dict(reversed(list(original.items())))))
        for key in original:
            changed=dict(original)
            changed[key]+='x'
            self.assertNotEqual(signature(original),signature(changed))


if __name__=='__main__':
    unittest.main()
