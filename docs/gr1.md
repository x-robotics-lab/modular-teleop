## Initial Setup

Follow the setup instructions provided with the robot.
Charge the robot (note: this robot typically requires a 220 V power source).

Connect to Wi-Fi `gr1p24my0066`, or alternatively use a wired Ethernet connection.

Install the fourier-grx library:
```
pip install fourier-grx
```

## Calibration

If your project requires use of the lower body or waist joints, follow the user manual to insert the metal pin(s) at the correct locations, then run the following calibration steps:
```
cd /fourier_bin/pythonscripts
python abs_run.py
python checkabsjson.py
python setmotorzeropos.py
```
