import json
import socket
import time

def send_cmd(cmd):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(('127.0.0.1', 9871))
        s.sendall(json.dumps(cmd).encode() + b'\n')
        buf = b""
        while b'\n' not in buf:
            data = s.recv(4096)
            if not data:
                break
            buf += data
        return json.loads(buf.decode().strip())

print("Reset:", send_cmd({"method": "reset_sim"}))
time.sleep(0.5)
print("Mode:", send_cmd({"method": "set_drive_mode", "params": {"mode": "2wd"}}))
time.sleep(2.0)
print("Lean:", send_cmd({"method": "set_lean", "params": {"lean_rad": 0.3}}))
for i in range(25):
    time.sleep(0.2)
    state = send_cmd({"method": "get_state"})["result"]
    print(f"t={state['timestamp']:.1f} pos={state['position']:.3f} pitch={state['pitch']:.3f} err_pos={state.get('ctrl/state_err_pos', 0):.3f}")
