import serial
import binascii
import time
import numpy as np
import serial.tools
import serial.tools.list_ports


class RealRobotiq2F85:
    def __init__(
        self,
        cfg,
    ):
        self.ser = serial.Serial(
            port=cfg.port,
            baudrate=cfg.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0,
        )
        self.finger_width = cfg.finger_width
        self.opened_length = cfg.opened_length
        self.time_sleep = 0.1
        self.is_closed = False

        self.clear_rAct_request = (
            b"\x09\x10\x03\xE8\x00\x03\x06\x00\x00\x00\x00\x00\x00\x73\x30"
        )
        self.set_rAct_request = (
            b"\x09\x10\x03\xE8\x00\x03\x06\x01\x00\x00\x00\x00\x00\x72\xE1"
        )
        self.close_request = (
            b"\x09\x10\x03\xE8\x00\x03\x06\x09\x00\x00\xFF\xFF\xFF\x42\x29"
        )
        self.open_request = (
            b"\x09\x10\x03\xE8\x00\x03\x06\x09\x00\x00\x00\xFF\xFF\x72\x19"
        )
        self.grasp_request = b"\x09\x04\x07\xD0\x00\x03\xB1\xCE"

        self.initialize()

    def initialize(self):
        self.ser.write(self.clear_rAct_request)
        time.sleep(self.time_sleep)
        self.ser.write(self.set_rAct_request)
        time.sleep(2.5)

    def close(self):
        self.is_closed = True
        self.ser.write(self.close_request)
        time.sleep(1.5)

    def open(self):
        self.is_closed = False
        self.ser.write(self.open_request)
        time.sleep(1.5)

    # Detect the Object Grasping
    def checkGrasp(self):
        self.ser.write(self.grasp_request)
        time.sleep(0.1)

        # Get grp response
        tmp_grp_data = self.ser.readline()
        time.sleep(0.1)

        # Preprocess grp response
        tmp_grp_data_split = tmp_grp_data.split(b"\t")
        grp_data = []
        grp_data_only = []

        # Decoding grp response
        for i in range(len(tmp_grp_data_split)):
            tmp_grp_data_decode = binascii.hexlify(tmp_grp_data_split[i]).decode(
                "utf-8"
            )
            grp_data = np.append(arr=grp_data, values=tmp_grp_data_decode)

        # Remove duplicate values
        for value in grp_data:
            if value not in grp_data_only:
                grp_data_only.append(value)

        # Check Grasp Detect
        if grp_data_only[2] == "0406b900":
            return True  # Grasp Success!!!

        else:
            return False  # Grasp Fail...

    def disconnect(self):
        self.ser.close()
