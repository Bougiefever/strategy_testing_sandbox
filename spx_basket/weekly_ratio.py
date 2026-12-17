import pandas as pd
import numpy as np
from datetime import datetime, time
from pathlib import Path

class WeeklyRatio:
     params = {
        'start_date': datetime(2022, 1, 1),
        'end_date': datetime(2024, 12, 31),
        'open_time': time(10, 27),
        'expiration_time':time(16, 0),
        'target_delta': -0.12,
        'target_dte': 7,
        'ticker': 'SPXW',
        'profit_pct_target': 0.50,
        'sl_pct_target': -3.0,
        'pcs_width': 50,
        'quantity': 1,
     }