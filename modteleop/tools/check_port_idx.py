from serial.tools import list_ports

print("Searching for serial ports...")
com_ports_list = list(list_ports.comports())
for i, p in enumerate(com_ports_list):
    if p:
        # assumes Linux
        if "CP2102" in str(p):
            print(f"!!! Found {i}:", str(p))
        else:
            print(f"Found {i}:", str(p))
