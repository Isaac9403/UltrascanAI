#!/bin/bash
# ensure a model file exists
python baseline.py    # trains on dummy data and saves plane_detector.pth

python training.py
python measurement.py
python pipeline.py
python mobile.py
