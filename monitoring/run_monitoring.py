import time
import os

while True:

    os.system("python monitoring/drift_detection.py")

    # Run every 24 hours
    time.sleep(86400)