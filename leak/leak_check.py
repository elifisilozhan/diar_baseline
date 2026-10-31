import re, tarfile

def videos(path):
    return {l.strip().rsplit("_c_", 1)[0] for l in open(path) if l.strip()}

tr, va, te = videos("train.list"), videos("val.list"), videos("test.list")
print(f"AVA-AVD filmleri: train {len(tr)}, val {len(va)}, test {len(te)}")
print("test & train:", sorted(te & tr) or "yok")
print("test & val  :", sorted(te & va) or "yok")

for split in ["train", "val"]:
    names = tarfile.open(f"ava_activespeaker_{split}_v1.0.tar.bz2").getnames()
    asd = {re.sub(r"-activespeaker\.csv$", "", n.split("/")[-1]) for n in names if n.endswith(".csv")}
    common = sorted(te & asd)
    print(f"ActiveSpeaker {split} ({len(asd)} film) icinde AVA-AVD test filmi: {len(common)} / {len(te)}")
    if common:
        print("   ", common)
