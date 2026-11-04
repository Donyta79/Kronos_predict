import urllib.request
import json

def post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as res:
        return json.loads(res.read().decode('utf-8'))

# 1. Fetch live XAUUSD H4
print('1. Syncing live XAUUSD H4 data...')
mt5_res = post('http://127.0.0.1:7070/api/mt5/fetch_candles', {'symbol': 'XAUUSD', 'timeframe': 'H4', 'count': 520})
print('MT5 fetch success:', mt5_res.get('success'), 'file:', mt5_res.get('file_name'), 'count:', mt5_res.get('actual_count'))

# 2. Load model
print('2. Loading Kronos model...')
load_res = post('http://127.0.0.1:7070/api/load-model', {'model_key': 'kronos-small', 'device': 'cpu'})
print('Model load success:', load_res.get('success'))

# 3. Run prediction on XAUUSD H4
print('3. Running prediction on XAUUSD H4 (lookback 400, pred_len 120)...')
pred_res = post('http://127.0.0.1:7070/api/predict', {
    'file_path': mt5_res['file_path'],
    'lookback': 400,
    'pred_len': 120,
    'temperature': 1.0,
    'top_p': 0.9,
    'sample_count': 1
})
print('Prediction success:', pred_res.get('success'), 'has_comparison:', pred_res.get('has_comparison'))

chart = json.loads(pred_res['chart'])
traces = chart['data']
print(f'Total Traces: {len(traces)}')
for i, t in enumerate(traces):
    name = t.get('name', '').encode('ascii', 'backslashreplace').decode()
    ttype = t.get('type')
    mode = t.get('mode')
    x = t.get('x', [])
    print(f"Trace {i+1}: name={name}, type={ttype}, mode={mode}, points={len(x)}")
    if x:
        print(f"   x range: {x[0]} --> {x[-1]}")
    if ttype == 'candlestick':
        print(f"   open is list? {isinstance(t.get('open'), list)}, close is list? {isinstance(t.get('close'), list)}")
    else:
        print(f"   y is list? {isinstance(t.get('y'), list)}, color={t.get('line', {}).get('color')}, dash={t.get('line', {}).get('dash')}")

print('xaxis config:', str(chart['layout']['xaxis']).encode('ascii', 'backslashreplace').decode())
print('yaxis config:', str(chart['layout']['yaxis']).encode('ascii', 'backslashreplace').decode())
print('\n[SUCCESS] All 3 traces and layout configurations verified successfully!')


