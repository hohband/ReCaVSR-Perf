import hashlib, json, os, subprocess, time
from pathlib import Path
import numpy as np

root = Path(r'C:\recavsr_vk_opt\shapes')
exe = Path(r'C:\recavsr_vk_opt\vk_gemm_bench.exe')
spv = Path(r'C:\recavsr_vk_opt\gemm_fp16.spv')
env = dict(os.environ); env['PATH'] = r'C:\Windows\system32;C:\Windows'
shapes = json.loads((root / 'shapes.json').read_text())
out = []
h = hashlib.sha256(exe.read_bytes()).hexdigest()
for s in shapes:
    M, N, K = s['M'], s['N'], s['K']
    rng = np.random.default_rng(1234 + M + N)
    A = (rng.standard_normal((M, K), dtype=np.float32) * 0.2).astype(np.float16)
    ap = root / 'current_a.bin'; ap.write_bytes(A.tobytes())
    cp = root / 'current_c.bin'; jp = root / f"{s['tag']}.json"
    cmd = [str(exe), '--mode', 'single', '--spv', str(spv), '--a', str(ap), '--b', str(root / s['weight_file']), '--M', str(M), '--N', str(N), '--K', str(K), '--reps', '5', '--warmups', '1', '--runs', '3', '--json', str(jp), '--out', str(cp)]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    j = json.loads(jp.read_text()) if jp.exists() else {'error': 'no json'}
    err = {}
    if p.returncode == 0 and cp.exists():
        C = np.fromfile(cp, dtype=np.float32).reshape(M, N)[:8]
        B = np.fromfile(root / s['weight_file'], dtype=np.float16).reshape(K, N)[: , :].astype(np.float32)
        ref = A[:8].astype(np.float32) @ B
        d = np.abs(C - ref); mse = float(np.mean(d*d))
        err = {'mae': float(d.mean()), 'max_abs': float(d.max()), 'psnr_vs_fp16_matmul_db': (float('inf') if mse==0 else 10*np.log10(255.0**2/mse)), 'corr': float(np.corrcoef(C.ravel(), ref.ravel())[0,1])}
        cp.unlink(missing_ok=True)
    ap.unlink(missing_ok=True)
    row = {'tag': s['tag'], 'M': M, 'N': N, 'K': K, 'rc': p.returncode, 'host_s': time.time()-t0,
           'median_ms': j.get('per_gemm_gpu_ms', j.get('per_gemm_wall_batch_ms', {})).get('median'), 'ms_values': j.get('per_gemm_gpu_ms', j.get('per_gemm_wall_batch_ms', {})).get('values'),
           'tflops': j.get('tflops_median'), 'device_local_allocated_current_bytes': j.get('device_local_allocated_current_bytes'), 'accuracy_sample8rows': err}
    out.append(row)
    print(tag if False else s['tag'], 'ms', row['median_ms'], 'TF', row['tflops'], 'mae', err.get('mae'), flush=True)
summary = {'exe_sha256': h, 'spv_sha256': hashlib.sha256(spv.read_bytes()).hexdigest(), 'clean_path': env['PATH'], 'results': out}
(root / 'amd_shape_suite.json').write_text(json.dumps(summary, indent=2))
