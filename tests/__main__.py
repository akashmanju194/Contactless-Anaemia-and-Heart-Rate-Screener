"""Run the project's function-based checks alongside unittest cases."""
import unittest
from tests import test_accumulate, test_datasets, test_flow, test_pipeline, test_screener

suite = unittest.defaultTestLoader.loadTestsFromModule(test_flow)
for module in (test_accumulate, test_datasets, test_pipeline, test_screener):
    for name, fn in vars(module).items():
        if name.startswith("test_") and callable(fn):
            suite.addTest(unittest.FunctionTestCase(fn))
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
