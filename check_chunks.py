import pickle

data = pickle.load(open('chunks.pkl', 'rb'))

for i, chunk in enumerate(data['chunks']):
    if 'TCS' in chunk or 'internship' in chunk.lower() or 'SRE' in chunk:
        print(f"--- Chunk {i} (Source: {data['metadata'][i]}) ---")
        print(chunk[:400])
        print()