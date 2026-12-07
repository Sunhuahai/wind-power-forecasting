"""在独立解释器中检查 F01 数值模块的传递依赖。"""
import subprocess
import sys


def test_f01_calculation_imports_without_storage_or_report_modules():
    code = """
import sys
from windpower.features import scada_matrix
from windpower.evaluation import scada_scores
for module in ('windpower.db.core', 'sqlalchemy', 'windpower.evaluation.scada_eval',
               'windpower.features.scada_samples', 'matplotlib.pyplot'):
    assert module not in sys.modules, module
"""
    subprocess.run([sys.executable, '-c', code], check=True)
