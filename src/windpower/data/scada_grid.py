"""F01 源记录的原生时间分辨率。可见延迟和预测范围由实验配置给出。"""
from datetime import timedelta

STEP_MINUTES = 10
STEP = timedelta(minutes=STEP_MINUTES)
STEPS_PER_DAY = timedelta(days=1) // STEP
