"""NSMC 감성 분석: prepare -> train (validation only) -> evaluate (test once).
실행: python project.py all / predict --text "재미있는 영화였다"
"""

import argparse, collections, hashlib, json, random, re, time, unicodedata, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
import joblib
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
for d in ("data", "artifacts", "results"):
    (ROOT / d).mkdir(exist_ok=True)


def save(obj, path):
    (ROOT / path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def seed():
    random.seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(CFG["threads"])
    torch.use_deterministic_algorithms(True)


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text)
    text = re.sub(r"\d+(?:\.\d+)?", " NUMTOKEN ", text)
    # 구두점과 어절 분리. 형태소 분석기는 사용하지 않음.
    text = re.sub(r"([^\w\s])", r" \1 ", text)
    return " ".join(text.split())


def tokens(text):
    return normalize(text).split()


def download():
    hashes = {}
    for split in ("train", "test"):
        p = ROOT / f"data/ratings_{split}.txt"
        if not p.exists():
            urllib.request.urlretrieve(
                f"https://raw.githubusercontent.com/e9t/nsmc/master/ratings_{split}.txt",
                p,
            )
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    prior = ROOT / "results/source_hashes.json"
    if not prior.exists():
        prior = ROOT / "reference_results/source_hashes.json"
    if prior.exists() and json.loads(prior.read_text()) != hashes:
        raise ValueError("원본 데이터 SHA256이 기존 실행과 다릅니다.")
    save(hashes, "results/source_hashes.json")


def clean(df):
    raw = len(df)
    df = df.dropna(subset=["document"]).copy()
    df["norm"] = df.document.map(normalize)
    df = df[df.norm.str.len() > 0]
    nonempty = len(df)
    # 같은 정규화 문장에 상충 라벨이 있으면 모두 제외.
    conflict = df.groupby("norm").label.nunique()
    bad = set(conflict[conflict > 1].index)
    df = df[~df.norm.isin(bad)]
    no_conflict = len(df)
    df = df.drop_duplicates("norm", keep="first").copy()
    return df, dict(
        raw=raw,
        empty_removed=raw - nonempty,
        conflict_rows_removed=nonempty - no_conflict,
        duplicates_removed=no_conflict - len(df),
        clean=len(df),
    )


def prepare():
    if (ROOT / "results/test_metrics.csv").exists():
        print("평가가 완료된 실행입니다. 기존 데이터와 어휘를 사용합니다.")
        return
    download()
    tr, ts = clean(pd.read_csv(ROOT / "data/ratings_train.txt", sep="\t"))
    te, es = clean(pd.read_csv(ROOT / "data/ratings_test.txt", sep="\t"))
    overlap = te.norm.isin(set(tr.norm))
    es["cross_split_removed"] = int(overlap.sum())
    te = te[~overlap].copy()
    # 공식 train에서만 고정된 층화 표본 추출; 공식 test의 잔여 전체 사용.
    pool, _ = train_test_split(
        tr,
        train_size=CFG["train_size"] + CFG["valid_size"],
        stratify=tr.label,
        random_state=CFG["seed"],
    )
    train, valid = train_test_split(
        pool, test_size=CFG["valid_size"], stratify=pool.label, random_state=CFG["seed"]
    )
    assert not (
        set(train.norm) & set(valid.norm)
        or set(train.norm) & set(te.norm)
        or set(valid.norm) & set(te.norm)
    )
    frames = {"train": train, "valid": valid, "test": te}
    for name, df in frames.items():
        df.to_pickle(ROOT / f"data/{name}.pkl")
        df[["id", "label"]].to_csv(ROOT / f"results/{name}_ids.csv", index=False)
    counts = collections.Counter(t for s in train.norm for t in s.split())
    words = sorted(
        (w for w, c in counts.items() if c >= CFG["min_freq"]),
        key=lambda w: (-counts[w], w),
    )[: CFG["max_vocab"] - 2]
    vocab = {"[PAD]": 0, "[UNK]": 1}
    vocab.update({w: i + 2 for i, w in enumerate(words)})
    save(vocab, "vocab.json")
    lens = train.norm.str.split().str.len()
    maxlen = min(CFG["max_length_cap"], max(1, int(np.quantile(lens, 0.95))))
    vv = [t for s in valid.norm for t in s.split()]
    stat = {
        "cleaning_train": ts,
        "cleaning_test": es,
        "sizes": {k: len(v) for k, v in frames.items()},
        "class_counts": {
            k: {str(a): int(b) for a, b in v.label.value_counts().items()}
            for k, v in frames.items()
        },
        "vocab_size": len(vocab),
        "valid_oov_count": sum(t not in vocab for t in vv),
        "valid_token_count": len(vv),
        "valid_oov_rate": sum(t not in vocab for t in vv) / len(vv),
        "max_length": maxlen,
        "train_truncation_rate": float((lens > maxlen).mean()),
        "train_length_median": float(lens.median()),
        "near_duplicate_note": "정규화 문장 일치만 제거; 의미상 유사한 변형 문장을 완전히 판별하지는 못함",
    }
    save(stat, "results/data_summary.json")
    save(
        [
            {
                "sentence": s,
                "tokens": tokens(s),
                "ids": [vocab.get(t, 1) for t in tokens(s)],
            }
            for s in train.document.head(3)
        ],
        "results/token_examples.json",
    )
    print("DATA", stat, flush=True)


def encode(text, vocab, maxlen):
    return [vocab.get(t, 1) for t in tokens(text)][:maxlen] or [1]


class Reviews(Dataset):
    def __init__(self, df, vocab, maxlen):
        self.x = [torch.tensor(encode(s, vocab, maxlen)) for s in df.document]
        self.y = df.label.tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(rows):
    x, y = zip(*rows)
    return (
        pad_sequence(x, batch_first=True),
        torch.tensor([len(v) for v in x]),
        torch.tensor(y),
    )


class SentimentGRU(nn.Module):
    def __init__(self, size, dropout):
        super().__init__()
        self.embedding = nn.Embedding(size, CFG["embedding_dim"], padding_idx=0)
        self.gru = nn.GRU(CFG["embedding_dim"], CFG["hidden_dim"], batch_first=True)
        # 1층 GRU 내장 dropout은 적용되지 않으므로 최종 은닉 상태에 별도 적용.
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(CFG["hidden_dim"], 2)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(
            self.embedding(x), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.gru(packed)
        return self.fc(self.dropout(h[-1]))


def loader(df, vocab, maxlen, shuffle=False):
    return DataLoader(
        Reviews(df, vocab, maxlen),
        batch_size=CFG["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(CFG["seed"]),
    )


def score(y, p):
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
    }


def infer(model, dl):
    model.eval()
    probs = []
    with torch.no_grad():
        for x, lengths, _ in dl:
            probs.extend(torch.softmax(model(x, lengths), 1)[:, 1].tolist())
    return np.array(probs)


def bow(df, vocab, maxlen):
    rows = []
    cols = []
    vals = []
    for i, s in enumerate(df.document):
        for j, n in collections.Counter(encode(s, vocab, maxlen)).items():
            rows.append(i)
            cols.append(j)
            vals.append(n)
    return csr_matrix(
        (vals, (rows, cols)), shape=(len(df), len(vocab)), dtype=np.float64
    )


def train_models():
    if (ROOT / "results/test_metrics.csv").exists():
        print("평가가 완료되어 재학습하지 않습니다. 저장된 결과를 확인하세요.")
        return
    seed()
    vocab = read("vocab.json")
    maxlen = read("results/data_summary.json")["max_length"]
    tr = pd.read_pickle(ROOT / "data/train.pkl")
    va = pd.read_pickle(ROOT / "data/valid.pkl")
    records = []
    major = int(tr.label.mode().iloc[0])
    save({"majority": major}, "artifacts/baseline.json")
    records.append(
        {
            "model": "A_majority",
            **score(va.label, np.full(len(va), major)),
            "seconds": 0.0,
            "best_epoch": 0,
        }
    )
    start = time.perf_counter()
    nb = MultinomialNB(alpha=1.0).fit(bow(tr, vocab, maxlen), tr.label)
    seconds = time.perf_counter() - start
    joblib.dump(nb, ROOT / "artifacts/naive_bayes.joblib")
    records.append(
        {
            "model": "NB",
            **score(va.label, nb.predict(bow(va, vocab, maxlen))),
            "seconds": seconds,
            "best_epoch": 0,
        }
    )
    history = []
    for name, dropout in zip(("B_GRU", "C_GRU"), CFG["dropouts"]):
        seed()
        model = SentimentGRU(len(vocab), dropout)
        opt = torch.optim.Adam(model.parameters(), lr=CFG["learning_rate"])
        train_dl = loader(tr, vocab, maxlen, True)
        valid_dl = loader(va, vocab, maxlen)
        best = -1.0
        bad = 0
        start = time.perf_counter()
        bestepoch = 0
        for epoch in range(1, CFG["epochs"] + 1):
            model.train()
            loss_sum = 0
            for x, lengths, y in train_dl:
                opt.zero_grad()
                loss = nn.functional.cross_entropy(model(x, lengths), y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += loss.item() * len(y)
            metrics = score(va.label, (infer(model, valid_dl) >= 0.5).astype(int))
            row = {
                "model": name,
                "epoch": epoch,
                "train_loss": loss_sum / len(tr),
                **metrics,
            }
            history.append(row)
            print(row, flush=True)
            if metrics["macro_f1"] > best:
                best = metrics["macro_f1"]
                bad = 0
                bestepoch = epoch
                torch.save(
                    {"state_dict": model.state_dict(), "dropout": dropout},
                    ROOT / f"artifacts/{name}.pt",
                )
            else:
                bad += 1
                if bad >= CFG["patience"]:
                    break
        ck = torch.load(
            ROOT / f"artifacts/{name}.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(ck["state_dict"])
        records.append(
            {
                "model": name,
                **score(va.label, (infer(model, valid_dl) >= 0.5).astype(int)),
                "seconds": time.perf_counter() - start,
                "best_epoch": bestepoch,
                "parameters": sum(p.numel() for p in model.parameters()),
            }
        )
    pd.DataFrame(history).to_csv(ROOT / "results/history.csv", index=False)
    pd.DataFrame(records).to_csv(ROOT / "results/validation_metrics.csv", index=False)
    selected = max(records, key=lambda r: r["macro_f1"])["model"]
    save(
        {
            "selected_model": selected,
            "selection": "validation macro-F1; fixed before test",
            "records": records,
        },
        "results/selection.json",
    )
    print("SELECTED", selected, flush=True)


def load_gru(name, vocab):
    ck = torch.load(
        ROOT / f"artifacts/{name}.pt", map_location="cpu", weights_only=True
    )
    model = SentimentGRU(len(vocab), ck["dropout"])
    model.load_state_dict(ck["state_dict"])
    return model


def predict_all(df):
    vocab = read("vocab.json")
    maxlen = read("results/data_summary.json")["max_length"]
    major = read("artifacts/baseline.json")["majority"]
    nb = joblib.load(ROOT / "artifacts/naive_bayes.joblib")
    p = {
        "A_majority": np.full(len(df), major, dtype=float),
        "NB": nb.predict_proba(bow(df, vocab, maxlen))[:, 1],
    }
    for name in ("B_GRU", "C_GRU"):
        p[name] = infer(load_gru(name, vocab), loader(df, vocab, maxlen))
    return p


def evaluate():
    if (ROOT / "results/test_metrics.csv").exists():
        print("기존 test 결과 유지. 설정 변경 후 test 재탐색 금지.")
        return
    seed()
    selection = read("results/selection.json")
    te = pd.read_pickle(ROOT / "data/test.pkl")
    probs = predict_all(te)
    results = []
    preds = pd.DataFrame(
        {
            "id": te.id.values,
            "label": te.label.values,
            "length": te.norm.str.split().str.len().values,
        }
    )
    cms = {}
    for name, p in probs.items():
        pred = (p >= 0.5).astype(int)
        results.append({"model": name, **score(te.label, pred)})
        preds[name] = pred
        cms[name] = confusion_matrix(te.label, pred, labels=[0, 1]).tolist()
    pd.DataFrame(results).to_csv(ROOT / "results/test_metrics.csv", index=False)
    preds.to_csv(ROOT / "results/test_predictions.csv", index=False)
    save(cms, "results/confusion_matrices.json")
    selected = selection["selected_model"]
    pred = preds[selected].values
    errors = (
        te.loc[pred != te.label.values, ["id", "document", "label"]].head(10).copy()
    )
    indices = np.flatnonzero(pred != te.label.values)[:10]
    errors["prediction"] = pred[indices]
    errors["positive_probability"] = probs[selected][indices]
    vocab = read("vocab.json")
    errors["oov_ratio"] = [
        sum(t not in vocab for t in tokens(s)) / len(tokens(s)) for s in errors.document
    ]
    errors.to_csv(ROOT / "results/errors.csv", index=False, encoding="utf-8-sig")
    examples = pd.DataFrame(
        {
            "document": [
                "스토리도 재미있고 배우들 연기도 좋았다.",
                "너무 지루해서 끝까지 보기 힘들었다.",
                "처음에는 별로였지만 마지막 장면은 감동적이었다.",
                "영상은 아름다운데 이야기는 너무 뻔하다.",
                "다시 보고 싶을 만큼 재미있는 영화였다.",
            ],
            "label": [1, 0, 1, 0, 1],
        }
    )
    fresh = predict_all(examples)
    for name, p in fresh.items():
        examples[name] = (p >= 0.5).astype(int)
    examples.rename(columns={"label": "intended_label"}).to_csv(
        ROOT / "results/new_inputs.csv", index=False, encoding="utf-8-sig"
    )
    print(pd.DataFrame(results).to_string(index=False), flush=True)


def predict(text):
    seed()
    df = pd.DataFrame({"document": [text], "label": [0]})
    p = predict_all(df)
    return {
        name: {
            "label": "긍정" if prob[0] >= 0.5 else "부정",
            "positive_probability": float(prob[0]),
        }
        for name, prob in p.items()
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command", choices=["all", "prepare", "train", "evaluate", "predict"]
    )
    ap.add_argument("--text", default="정말 재미있는 영화였다")
    args = ap.parse_args()
    if args.command == "all":
        if (ROOT / "results/test_metrics.csv").exists():
            print("완료된 결과가 있습니다. predict 또는 결과 파일을 확인하세요.")
        else:
            prepare()
            train_models()
            evaluate()
    elif args.command == "prepare":
        prepare()
    elif args.command == "train":
        train_models()
    elif args.command == "evaluate":
        evaluate()
    else:
        print(json.dumps(predict(args.text), ensure_ascii=False, indent=2))
