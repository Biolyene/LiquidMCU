"""Loopback-only static files and a one-to-one frame relay. Python 3.10+."""
import asyncio
import http
import json
import mimetypes
import sys
import webbrowser
from pathlib import Path
from websockets.asyncio.server import serve
from websockets.http11 import Response
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed

ROOT = Path(__file__).resolve().with_name("web")
ADDR = "127.0.0.1"
HIL = sys.argv[sys.argv.index("--hil")+1] if "--hil" in sys.argv else None
BPTT = "--bptt" in sys.argv
AC = "--ac" in sys.argv
PORT = (8749 if AC else 8748 if BPTT else 8747) if HIL else 8746
HOST = f"{ADDR}:{PORT}"
BASE = "http://" + HOST
clients = {}
lock = asyncio.Lock()
epoch = 0

def route(conn, req):
    if req.headers.get("Host") != HOST:
        return conn.respond(http.HTTPStatus.FORBIDDEN, "Local access only")
    if HIL and req.path.split("?",1)[0] in ("/p4", "/link/p4"):
        return conn.respond(http.HTTPStatus.NOT_FOUND, "Hardware mode uses one page")
    if req.path in ("/link/plant", "/link/p4"):
        if req.headers.get("Origin") != BASE:
            return conn.respond(http.HTTPStatus.FORBIDDEN, "Unexpected origin")
        return None
    name = req.path.split("?",1)[0]
    if AC and name == "/":
        name="/ac.html"
    path = (ROOT / ("index.html" if name in ("/", "/p4") else name.lstrip("/"))).resolve()
    if ROOT not in path.parents or not path.is_file():
        return conn.respond(http.HTTPStatus.NOT_FOUND, "Not found")
    body = path.read_bytes()
    kind = {".mjs": "text/javascript", ".wasm": "application/wasm",
            ".html": "text/html; charset=utf-8", ".css":"text/css"}.get(
                path.suffix, mimetypes.guess_type(path.name)[0] or "application/octet-stream")
    return Response(200,"OK", Headers({"Content-Type":kind,"Content-Length":str(len(body)),
                    "Cache-Control":"no-store","X-Content-Type-Options":"nosniff",
                    "Cross-Origin-Resource-Policy":"same-origin","X-Frame-Options":"DENY"}),body)

async def announce():
    global epoch
    epoch += 1
    for client in list(clients.values()):
        try:
            await client.send(json.dumps(dict(type="link", paired=len(clients)==2, epoch=epoch)))
        except ConnectionClosed:
            pass

async def actor_critic(ws):
    from ac_link import ACBoard
    if lock.locked():
        await ws.close(4001,"Hardware in use")
        return
    async with lock:
        try:
            board=ACBoard(HIL)
            try:
                await ws.send(json.dumps(board.info))
                async for raw in ws:
                    response=await asyncio.to_thread(board.handle,json.loads(raw))
                    await ws.send(json.dumps(response))
            finally:
                board.close()
        except ConnectionClosed:
            pass
        except (ValueError,OSError,RuntimeError,TypeError,KeyError,AttributeError,OverflowError) as exc:
            print("AC:",exc,flush=True)
            await ws.close(4010,"Check P4 UART or RAM image")

async def hardware(ws):
    """A plant on localhost can request validated cart frames only."""
    from p4_serial import Board
    global epoch
    if lock.locked():
        await ws.close(4001,"Hardware in use")
        return
    async with lock:
        epoch += 1
        try:
            board=Board(HIL)
            try:
                if BPTT != ("window" in board.info):
                    raise ValueError("Use the matching firmware and server")
                await ws.send(json.dumps(dict(type="link", paired=True, epoch=epoch, hardware=board.info)))
                async for raw in ws:
                    m=json.loads(raw)
                    if m.get("epoch")!=epoch or m.get("type")!="sensor":
                        continue
                    if BPTT and m["mode"]==0 and m["n"]==0:
                        cfg={"8-all":(8,True),"8-head":(8,False),"1000-all":(1000,True),"1-all":(1,True)}
                        await asyncio.to_thread(board.configure,*cfg[m["training"]])
                    a=await asyncio.to_thread(board.frame,m["n"],m["q"],m["mode"],m["label"])
                    if BPTT and m["n"]==999:
                        a["changed"]=(await asyncio.to_thread(board.query))["changed"]
                    await ws.send(json.dumps(dict(type="action",epoch=epoch,n=m["n"],run=m["run"],**a)))
            finally:
                board.close()
        except ConnectionClosed:
            pass
        except (ValueError,OSError,RuntimeError,TypeError,KeyError,AttributeError,OverflowError) as exc:
            print("HIL:",exc,flush=True)
            await ws.close(4010,"Check board, UART and RAM image")

async def relay(ws):
    role = ws.request.path.rsplit("/",1)[-1]
    other = "p4" if role=="plant" else "plant"
    async with lock:
        if role in clients:
            await ws.close(4001,"Role already in use")
            return
        clients[role] = ws
        await announce()
    try:
        async for raw in ws:
            msg=json.loads(raw)
            if msg.get("epoch")!=epoch or msg.get("type")!=("sensor" if role=="plant" else "action"):
                continue
            peer=clients.get(other)
            if peer:
                try:
                    await peer.send(raw)
                except ConnectionClosed:
                    break
    except (ConnectionClosed, ValueError, AttributeError):
        pass
    finally:
        async with lock:
            clients.pop(role,None)
            await announce()

def auto_port():
    from serial.tools.list_ports import comports
    ports = [p.device for p in comports() if (p.vid,p.pid) == (0x1a86,0x55d3)]
    if len(ports) != 1:
        raise SystemExit("Expected one CH343. Specify the P4 UART, e.g. start-hil.cmd COM3")
    return ports[0]

async def main():
    global HIL, HOST, BASE
    if HIL == "auto":
        HIL = auto_port()
    reload_ram = HIL and "--load" in sys.argv
    if reload_ram:
        from load_ram import load
        print(f"Loading RAM image on {HIL}. Flash will be left intact.",flush=True)
        load(HIL,BPTT,AC)
    # A launcher can coexist with an idle bridge left open from a previous session.
    async with serve(actor_critic if AC else hardware if HIL else relay,ADDR,0 if reload_ram else PORT,
                     process_request=route,compression=None,max_size=1024) as server:
        HOST = f"{ADDR}:{server.sockets[0].getsockname()[1]}"
        BASE = "http://" + HOST
        if HIL:
            print(f"MuJoCo + physical ESP32-P4 on {HIL}    {BASE}/    Ctrl+C to stop",flush=True)
            if "--open" in sys.argv:
                webbrowser.open_new_tab(BASE+"/")
            await asyncio.Future()
        print(f"MuJoCo    {BASE}/\nESP32-P4  {BASE}/p4\nCtrl+C to stop",flush=True)
        if "--open" in sys.argv:
            webbrowser.open_new_tab(BASE+"/p4")
            webbrowser.open_new_tab(BASE+"/")
        await asyncio.Future()

if __name__=="__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
