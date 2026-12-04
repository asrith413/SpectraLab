"""Run an isolated PostgreSQL/Redis/Celery/HTTPS-JWKS integration smoke test."""

import argparse
import json
import os
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import jwt
import psycopg
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID
from redis import Redis
from redis.exceptions import RedisError


def clock():
    return datetime.now(timezone.utc)


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


def wait_for(check, description, seconds=45):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        try:
            result=check()
            if result:
                return result
        except (httpx.TransportError,psycopg.OperationalError,OSError,RedisError):
            pass
        time.sleep(.1)
    raise TimeoutError(f"Timed out waiting for {description}")


class Stack:
    def __init__(self, root):
        self.root=root
        self.processes=[]

    def process(self, name, program, env=None):
        path=self.root/f"{name}.log"
        with path.open("w") as log:
            p=subprocess.Popen(program,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        self.processes.append((p,path))
        return p

    def stop(self, proc, force=False):
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL if force else signal.SIGTERM)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=3)

    def close(self):
        for proc,_ in reversed(self.processes):
            self.stop(proc)

    def logs(self):
        for _,path in self.processes:
            print(f"--- {path.name} ---",file=sys.stderr)
            print("\n".join(path.read_text(errors="replace").splitlines()[-35:]),file=sys.stderr)


def start_test_jwks(root):
    tls_key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,"localhost")])
    certificate=(x509.CertificateBuilder().subject_name(name).issuer_name(name)
                 .public_key(tls_key.public_key()).serial_number(x509.random_serial_number())
                 .not_valid_before(clock()-timedelta(minutes=1)).not_valid_after(clock()+timedelta(hours=1))
                 .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]),critical=False)
                 .sign(tls_key,hashes.SHA256()))
    cert=root/"jwks-cert.pem"
    cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key=root/"jwks-tls.key"
    key.write_bytes(tls_key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    signing_key=ec.generate_private_key(ec.SECP256R1())
    jwk=jwt.algorithms.ECAlgorithm.to_jwk(signing_key.public_key(),as_dict=True)
    jwk.update(alg="ES256",kid="stack-test-key",use="sig")
    payload=json.dumps({"keys":[jwk]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_GET(self):
            if self.path!="/auth/v1/.well-known/jwks.json":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert,key)
    server.socket=context.wrap_socket(server.socket,server_side=True)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    origin=f"https://localhost:{server.server_port}"

    def token(subject,lifetime=300):
        value=jwt.encode({"sub":subject,"aud":"authenticated","iss":origin+"/auth/v1",
                          "exp":clock()+timedelta(seconds=lifetime)},signing_key,algorithm="ES256",
                         headers={"kid":"stack-test-key"})
        return {"Authorization":"Bearer "+value}

    return server,origin,cert,token


def smoke(stack,args):
    root=stack.root
    pg,bkr,api_port,proxy_port=(port() for i in range(4))
    pg_data=root/"pg"
    subprocess.run([args.postgres_bin/"initdb","-D",pg_data,"--no-sync","--auth=trust","--encoding=UTF8",
                    "--locale=C","--username=spectra"],check=True,stdout=subprocess.DEVNULL)
    stack.process("postgres",[args.postgres_bin/"postgres","-D",pg_data,"-h","127.0.0.1","-c",
                              "unix_socket_directories=","-p",str(pg)])
    pg_dsn=f"postgresql://spectra@127.0.0.1:{pg}/postgres"

    def database_ready():
        with psycopg.connect(pg_dsn,connect_timeout=1) as con:
            return con.execute("show server_version").fetchone()[0]

    postgres_version=wait_for(database_ready,"PostgreSQL")
    broker_data=root/"broker"
    broker_data.mkdir()
    redis_cmd=[args.redis_server,"--bind","127.0.0.1","--port",str(bkr),"--dir",broker_data,"--appendonly","yes"]
    redis_proc=stack.process("redis",redis_cmd)
    broker=Redis(host="127.0.0.1",port=bkr,socket_timeout=.2,socket_connect_timeout=.2)
    redis_version=wait_for(lambda:broker.info().get("redis_version"),"Redis")
    server,issuer,cert,token=start_test_jwks(root)
    try:
        env={**os.environ,"SPECTRA_ENV":"production","SPECTRA_DEV_IDENTITY":"0","SPECTRA_EXECUTOR":"celery",
             "SPECTRA_SUPABASE_URL":issuer,"SPECTRA_AUTH_AUDIENCE":"authenticated","SSL_CERT_FILE":str(cert),
             "SPECTRA_DATABASE":pg_dsn.replace("postgresql://","postgresql+psycopg://"),
             "SPECTRA_REDIS":f"redis://127.0.0.1:{bkr}/0","SPECTRA_ARTIFACTS":str(root/"artifacts"),
             "SPECTRA_S3_BUCKET":"","SPECTRA_ORIGINS":"https://spectralab.example"}
        python=sys.executable
        subprocess.run([python,"-m","alembic","upgrade","head"],env=env,check=True)
        for subject,workspace in (("smoke-owner","stack-owner"),("smoke-other","stack-other")):
            subprocess.run([python,"-m","services.api.bootstrap","--subject",subject,"--workspace",workspace],env=env,check=True)
        api_cmd=[python,"-m","uvicorn","services.api.app:app","--host","127.0.0.1","--port",str(api_port),"--no-access-log"]
        api_process=stack.process("api",api_cmd,env)
        dispatch_cmd=[python,"-m","services.worker.jobs"]
        dispatcher=stack.process("dispatcher",dispatch_cmd,env)
        worker_cmd=[python,"-m","celery","-A","services.worker.jobs:celery","worker","--pool=prefork",
                    "--concurrency=1","--queues=cpu","--hostname=smoke@localhost","--loglevel=INFO"]
        worker=stack.process("worker-before-loss",worker_cmd,env)
        origin=f"http://127.0.0.1:{api_port}"
        if args.nginx:
            conf=(Path("infra/nginx.conf").read_text().replace("listen 8080;",f"listen 127.0.0.1:{proxy_port};")
                  .replace("http://api:8000",f"http://127.0.0.1:{api_port}"))
            (root/"nginx.conf").write_text(f"""worker_processes 1;
pid {root}/nginx.pid;
error_log stderr;
events {{}}
http {{
access_log off;
client_body_temp_path {root}/req;
proxy_temp_path {root}/prox;
fastcgi_temp_path {root}/fast;
uwsgi_temp_path {root}/uw;
scgi_temp_path {root}/sc;
{conf}
}}
""",encoding="utf-8")
            stack.process("nginx",[args.nginx,"-p",root,"-c",root/"nginx.conf","-g","daemon off;"])
            origin=f"http://127.0.0.1:{proxy_port}"
        with httpx.Client(base_url=origin,timeout=25,trust_env=False) as browser:
            root_api="/api/v1"
            resource=root_api+"/workspaces/stack-owner"
            owner=token("smoke-owner")
            other=token("smoke-other")

            def fetch(method,path,code=200,auth=owner,**kwargs):
                result=browser.request(method,path,headers={**auth,**kwargs.pop("headers",{})},**kwargs)
                assert result.status_code==code,(path,result.status_code,result.text[:500])
                return result

            def state(job):
                return fetch("GET",resource+f"/runs/{job}").json()["state"]

            def launch(epochs,key):
                return fetch("POST",resource+"/experiments/pilot/runs",202,
                             headers={"Idempotency-Key":key},json={"epochs":epochs,"sources":80}).json()["id"]

            wait_for(lambda:browser.get(root_api+"/ready").status_code==200,"API readiness",seconds=20)
            fetch("GET",root_api+"/workspaces",401,auth=token("smoke-owner",-10))
            assert fetch("GET",root_api+"/workspaces").json()[0]["id"]=="stack-owner"
            preflight=browser.options(root_api+"/workspaces",headers={"Origin":"https://spectralab.example",
                                      "Access-Control-Request-Method":"GET","Access-Control-Request-Headers":"Authorization"})
            assert preflight.status_code==200 and preflight.headers["access-control-allow-origin"]=="https://spectralab.example"

            run=launch(8,"worker-loss")
            wait_for(lambda:state(run)=="running","first worker claim")
            stack.stop(worker,force=True)
            # Shorten only the test's orphan lease. Production uses its normal lease duration.
            with psycopg.connect(pg_dsn) as con:
                con.execute("update runs set lease=now()-interval '1 second' where id=%s and state='running'",(run,))
            wait_for(lambda:state(run)=="queued","orphan requeue")
            assert launch(8,"worker-loss")==run
            worker=stack.process("worker-after-loss",worker_cmd,env)
            replay_start=time.monotonic()
            with browser.stream("GET",resource+f"/runs/{run}/events",headers={**owner,"Accept":"text/event-stream"}) as sse:
                assert sse.status_code==200
                first=next(sse.iter_lines())
                assert first==": connected",first
                first_event_ms=(time.monotonic()-replay_start)*1000
            assert first_event_ms<1500,first_event_ms
            wait_for(lambda:state(run)=="succeeded","retried CPU run",seconds=100)
            attempt_rows=fetch("GET",resource+f"/runs/{run}/attempts").json()
            assert [x["outcome"] for x in attempt_rows]==["worker_lost","succeeded"],attempt_rows

            samples=fetch("GET",resource+f"/runs/{run}/samples").json()[:2]
            selection={"run":run,"sample_id":samples[0]["id"]}
            bundle="dae-estimated"
            result=fetch("POST",resource+f"/models/{bundle}/infer",json=selection).json()
            saved=fetch("POST",resource+"/analyses",201,json={**selection,"bundle":bundle}).json()["id"]
            report=fetch("POST",resource+"/reports",202,json={"run":run}).json()["id"]
            batch=fetch("POST",resource+f"/models/{bundle}/batches",202,
                        json={"run":run,"sample_ids":[sample["id"] for sample in samples]}).json()["id"]
            fetch("GET",resource+f"/runs/{run}/events",404,auth=other)
            fetch("GET",root_api+f"/workspaces/stack-other/reports/{report}/pdf",404,auth=other)
            fetch("POST",resource+f"/models/{bundle}/infer",404,auth=other,json=selection)
            fetch("GET",resource+f"/analyses/{saved}",404,auth=other)
            for job in (report,batch):
                wait_for(lambda:state(job)=="succeeded",f"completed {job}")
            metrics=fetch("GET",resource+f"/runs/{run}/metrics").json()
            assert fetch("GET",resource+f"/reports/{report}/json").json()["evaluation"]==metrics["evaluation"]
            assert fetch("GET",resource+f"/reports/{report}/pdf").content.startswith(b"%PDF-")
            assert fetch("GET",resource+f"/reports/{report}/csv").text.startswith("bundle,scope,group")
            assert fetch("GET",resource+f"/batches/{batch}/json").json()["predictions"][0]["score"]==result["score"]

            timeline=fetch("GET",resource+f"/runs/{run}/events").json()
            replay=fetch("GET",resource+f"/runs/{run}/events",headers={"Accept":"text/event-stream",
                         "Last-Event-ID":str(timeline[-2]["id"])}).text
            assert f"id: {timeline[-1]['id']}\n" in replay and f"id: {timeline[-2]['id']}\n" not in replay

            stack.stop(redis_proc)
            wait_for(lambda:browser.get(root_api+"/ready").status_code==503,"broker outage readiness")
            queued=launch(2,"broker-outage")
            assert state(queued)=="queued"
            cancel=launch(2,"cancelled-after-outage")
            assert fetch("POST",resource+f"/runs/{cancel}/cancel").json()["state"]=="cancelled"
            redis_proc=stack.process("redis-restart",redis_cmd)
            wait_for(lambda:broker.ping(),"Redis recovery")
            wait_for(lambda:state(queued)=="succeeded","queued run after broker recovery",seconds=100)
            stack.stop(api_process)
            stack.stop(dispatcher)
            stack.stop(worker)
            stack.process("api-restart",api_cmd,env)
            stack.process("dispatcher-restart",dispatch_cmd,env)
            stack.process("worker-restart",worker_cmd,env)
            wait_for(lambda:browser.get(root_api+"/ready").status_code==200,"readiness after restart")
            assert state(run)=="succeeded" and state(cancel)=="cancelled"
            reopened=fetch("GET",resource+f"/analyses/{saved}").json()
            assert reopened["calibrated"]["score"]==result["score"] and reopened["sample"]["iq"]==samples[0]["iq"]
            assert fetch("GET",resource+f"/reports/{report}/pdf").content.startswith(b"%PDF-")
            return {"postgresql":postgres_version,"redis":redis_version,"proxy":"Nginx" if args.nginx else "direct",
                    "cpu_run":run,"samples":metrics["evaluation"][bundle]["pooled"]["count"],
                    "first_sse_line_ms":round(first_event_ms,1),"inference_ms":round(result["milliseconds"],1),
                    "attempts":[x["outcome"] for x in attempt_rows],"report":"CSV/JSON/PDF",
                    "batch_samples":len(samples),"broker_outage":"queued then succeeded","cancellation":"cancelled",
                    "identity":"test HTTPS provider with locally signed ES256 JWTs","restart":"passed"}
    finally:
        server.shutdown()
        server.server_close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postgres-bin",type=Path,required=True)
    parser.add_argument("--redis-server",type=Path,required=True)
    parser.add_argument("--nginx",type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="spectra-stack-",dir=os.getenv("TMPDIR")) as folder:
        stack=Stack(Path(folder))
        try:
            print(json.dumps(smoke(stack,args),indent=2),flush=True)
        except Exception:
            stack.logs()
            raise
        finally:
            stack.close()


if __name__=="__main__":
    main()
