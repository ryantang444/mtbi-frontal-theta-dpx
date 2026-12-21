"""List ds005114's S3 keys (to map session availability without downloading raw
EEG) and pull every *_events.tsv (~58KB each, ~13MB total). Events files are
small enough to keep locally, unlike the ~56GB of .set/.fdt raws."""
import os, re, urllib.request, xml.etree.ElementTree as ET

BUCKET = "https://s3.amazonaws.com/openneuro.org"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def list_all(prefix="ds005114/"):
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
        for c in root.findall(NS + "Contents"):
            keys.append((c.find(NS + "Key").text, int(c.find(NS + "Size").text)))
        if root.findtext(NS + "IsTruncated") == "true":
            token = root.findtext(NS + "NextContinuationToken")
        else:
            break
    return keys

keys = list_all()
print(f"total keys: {len(keys)}", flush=True)
with open(os.path.join(OUT, "s3_manifest.tsv"), "w") as f:
    f.write("key\tsize\n")
    for k, s in keys:
        f.write(f"{k}\t{s}\n")

ev = [(k, s) for k, s in keys if k.endswith("_events.tsv")]
print(f"events files: {len(ev)}  total MB: {sum(s for _, s in ev)/1e6:.1f}", flush=True)
dest = os.path.join(OUT, "events")
for i, (k, s) in enumerate(ev, 1):
    out = os.path.join(dest, os.path.basename(k))
    if os.path.exists(out) and os.path.getsize(out) == s:
        continue
    urllib.request.urlretrieve(f"{BUCKET}/{k}", out)
    if i % 25 == 0:
        print(f"  {i}/{len(ev)}", flush=True)
print("done", flush=True)
