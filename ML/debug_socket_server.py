import socket, json, time, sys

HOST, PORT = "127.0.0.1", 5555
RESPONSE = json.dumps({"status":"OK","direction":"HOLD","confidence":0.5,"no_trade":True}) + "\n"

def ts():
    return time.strftime("%H:%M:%S", time.localtime())

def hex_dump(data, limit=200):
    chunk = data[:limit]
    hex_part = " ".join(f"{b:02x}" for b in chunk)
    ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
    print(f"  HEX ({len(chunk)}/{len(data)} bytes): {hex_part}")
    print(f"  ASCII: {ascii_part}")

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind((HOST, PORT))
srv.listen(1)
print(f"[{ts()}] Listening on {HOST}:{PORT} ...")

while True:
    conn, addr = srv.accept()
    print(f"\n[{ts()}] === CONNECTION from {addr} ===")
    try:
        conn.settimeout(10)
        chunks = []
        while True:
            try:
                chunk = conn.recv(65536)
                if not chunk:
                    print(f"[{ts()}] Client sent EOF (0 bytes recv)")
                    break
                chunks.append(chunk)
                print(f"[{ts()}] Received {len(chunk)} bytes")
                # Check if we got a complete JSON or newline-terminated message
                if b"\n" in chunk or b"}" in chunk:
                    break
            except socket.timeout:
                print(f"[{ts()}] Recv timeout (10s), proceeding with {len(chunks)} chunks")
                break

        data = b"".join(chunks)
        print(f"[{ts()}] Total received: {len(data)} bytes")
        hex_dump(data)
        try:
            print(f"  JSON: {json.loads(data)}")
        except Exception:
            print(f"  (not valid JSON)")

        # Send response
        resp_bytes = RESPONSE.encode()
        conn.sendall(resp_bytes)
        print(f"[{ts()}] Sent {len(resp_bytes)} bytes: {RESPONSE.strip()}")

        # Wait for client to disconnect
        conn.settimeout(30)
        try:
            extra = conn.recv(4096)
            if not extra:
                print(f"[{ts()}] Client disconnected cleanly")
            else:
                print(f"[{ts()}] Client sent {len(extra)} more bytes after response")
                hex_dump(extra)
        except socket.timeout:
            print(f"[{ts()}] 30s wait expired, closing")
    except Exception as e:
        print(f"[{ts()}] ERROR: {e}")
    finally:
        conn.close()
        print(f"[{ts()}] === CONNECTION CLOSED ===")
