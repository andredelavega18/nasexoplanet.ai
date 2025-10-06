import sys
import pandas as pd
from joblib import load

def main(model_path, input_csv, output_csv):
    pipe = load(model_path)
    df = pd.read_csv(input_csv)
    probs = pipe.predict_proba(df)
    labels = pipe.classes_
    yp = pipe.predict(df)
    out = df.copy()
    out['pred_label'] = yp
    for i, lbl in enumerate(labels):
        out[f'proba_{lbl}'] = probs[:, i]
    out.to_csv(output_csv, index=False)
    print('✅ Guardado', output_csv)

if __name__ == '__main__':
    _, m, i, o = sys.argv
    main(m, i, o)
