import pickle
with open('test_results.pickle', 'rb') as f:
    data = pickle.load(f)
print('Keys:', list(data.keys()))
for k, v in data.items():
    print(f'{k}: {type(v)} - shape: {getattr(v, "shape", "N/A")}')
    if hasattr(v, '__len__') and len(v) < 10:
        print(f'  Sample: {v}')