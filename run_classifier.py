#!/usr/bin/env python3
"""
Скрипт запуску класичного GUI класифікатора військового транспорту.
"""

import sys
import os

# Додаємо поточну папку до шляху
sys.path.insert(0, os.path.dirname(__file__))

try:
    from app_gui import main
    main()
except ImportError as e:
    print(f"Помилка імпорту: {e}")
    print("Встановіть залежності: pip install -r requirements.txt")
except Exception as e:
    print(f"Помилка запуску: {e}")
